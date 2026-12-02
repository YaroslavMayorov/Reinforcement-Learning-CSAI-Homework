"""MLflow logging of the rewards of every algorithm, one experiment per game.

Every training run of the course logs its ``reward`` (Crafter and Go) and,
for Go, its ``elo`` against the number of training (gradient) steps, into
the MLflow experiment of its game. Pachi reference runs log constant Elo
levels for Go. Crafter references need recalibration for 10,000-step games.

Without the ``mlflow`` package every function still works and logs nothing.
"""
import os
from pathlib import Path

import numpy as np

# MLflow prints a hint for AI coding agents on import; students do not need it.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError:
    mlflow = None
    MlflowClient = None

TRACKING_DIR = Path(__file__).resolve().parents[2] / "mlflow_logs"

# Crafter references from 150-step episodes do not apply to 10,000-step runs.
# Go references are Elo of Pachi with 500, 2000 and 8000 games per move.
REFERENCES = {
    "Crafter": {"metric": "reward", "levels": {}},
    "Go": {"metric": "elo", "levels": {"Pachi 500": 231.0, "Pachi 2000": 289.0, "Pachi 8000": 372.0}},
}


class NoOpRun:
    """Stands in for a run when MLflow is not installed."""

    enabled = False

    def log_metric(self, name, value, step):
        pass

    def log_curve(self, name, values, steps):
        pass

    def end(self):
        pass


class Run:
    """One MLflow run: metrics against the training step."""

    enabled = True

    def __init__(self, experiment_id, run_name, params):
        self.client = MlflowClient()
        self.run_id = self.client.create_run(experiment_id, run_name=run_name).info.run_id
        for key, value in (params or {}).items():
            self.client.log_param(self.run_id, key, str(value))

    def log_metric(self, name, value, step):
        self.client.log_metric(self.run_id, name, float(value), step=int(step))

    def log_curve(self, name, values, steps):
        """Log ``values[i]`` at ``steps[i]`` for every ``i``."""
        for value, step in zip(values, steps):
            self.log_metric(name, value, step)

    def end(self):
        self.client.set_terminated(self.run_id)


def tracking_uri(tracking_dir=TRACKING_DIR):
    """The SQLite database of the runs (MLflow 3 no longer writes plain folders)."""
    tracking_dir = Path(tracking_dir).resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{tracking_dir / 'mlflow.db'}"


def _experiment_id(game, tracking_dir):
    mlflow.set_tracking_uri(tracking_uri(tracking_dir))
    experiment = mlflow.get_experiment_by_name(game)
    if experiment is not None:
        return experiment.experiment_id
    return mlflow.create_experiment(game)


def start_run(game, run_name, params=None, tracking_dir=TRACKING_DIR):
    """A new run in the experiment of ``game`` (``"Go"`` or ``"Crafter"``).

    Parameters
    ----------
    game : str
        Name of the experiment, the game.
    run_name : str
        Shown in the MLflow legend, e.g. ``"PG: proximal IS + causality"``.
    params : dict, optional
        Settings of the run, logged as parameters.
    tracking_dir : Path
        Where MLflow stores the runs (``mlflow_logs`` at the course root).

    Returns
    -------
    Run or NoOpRun
        Call ``log_metric``/``log_curve`` and ``end`` on it.
    """
    if mlflow is None:
        return NoOpRun()
    return Run(_experiment_id(game, tracking_dir), run_name, params)


def training_steps(gradient_steps):
    """Cumulative training steps after every iteration, from steps per iteration."""
    return np.cumsum(np.asarray(gradient_steps, dtype=np.int64))


def log_references(game, up_to_step, tracking_dir=TRACKING_DIR):
    """Draw the reference levels of ``game`` as horizontal lines up to ``up_to_step``.

    Every reference is a run of its own (created once) with its constant
    value at step 0 and at ``up_to_step``; a later call with a larger step
    extends the line.
    """
    if mlflow is None:
        return
    experiment_id = _experiment_id(game, tracking_dir)
    client = MlflowClient()
    reference = REFERENCES[game]
    existing = {run.info.run_name: run.info.run_id
                for run in client.search_runs([experiment_id], filter_string="tags.reference = 'true'")}
    for name, value in reference["levels"].items():
        run_id = existing.get(name)
        if run_id is None:
            run_id = client.create_run(experiment_id, run_name=name, tags={"reference": "true"}).info.run_id
            client.log_metric(run_id, reference["metric"], value, step=0)
        client.log_metric(run_id, reference["metric"], value, step=int(up_to_step))
        client.set_terminated(run_id)


def describe(game, tracking_dir=TRACKING_DIR):
    """How to open the plots, as text for the notebook."""
    if mlflow is None:
        return "MLflow is not installed (pip install mlflow); nothing was logged."
    return (f"Logged to the MLflow experiment '{game}' in {Path(tracking_dir).resolve()}. "
            f"Open the plots with:  mlflow ui --backend-store-uri {tracking_uri(tracking_dir)}\n"
            "then, in the experiment, the chart view: one chart per metric, every run on it.")
