"""Checks of the progress bars (``source/.code/progress.py`` and their users).

Run from the course folder:  ``.venv/bin/python go/test_progress.py``
"""

import concurrent.futures
import contextlib
import importlib
import io
import sys
import types
from unittest.mock import patch

import numpy as np
import torch

from test_go_env import load_go_env


def captured(function, *args, **kwargs):
    """The result of ``function`` and what it printed."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = function(*args, **kwargs)
    return result, output.getvalue()


def test_format_duration(progress):
    assert progress.format_duration(0) == "0:00"
    assert progress.format_duration(75) == "1:15"
    assert progress.format_duration(3700) == "1:01:40"
    print("format_duration")


def test_bar_counts_and_ends(progress):
    def run():
        bar = progress.ProgressBar(4, "games", redraw_seconds=0)
        for _ in range(4):
            bar.update(win_rate="50%")
        return bar
    bar, text = captured(run)
    lines = text.split("\r")
    assert bar.done == 4 and text.endswith("\n")
    assert "1/4" in lines[1] and "left, ends" in lines[1] and "win rate 50%" in lines[1]
    assert "4/4" in lines[-1] and "done" in lines[-1]
    def shrinking():
        bar = progress.ProgressBar(2, "games", redraw_seconds=0)
        bar.update(wins="1/1", note="a long metric that makes the line long")
        bar.update(wins="1/2", note="")
    _, text = captured(shrinking)
    first, last = text.split("\r")[1], text.split("\r")[2].rstrip("\n")
    assert len(last) >= len(first), "the last line does not cover the previous one"
    assert last.rstrip().endswith("wins 1/2  note"), last
    _, silent = captured(lambda: progress.ProgressBar(3, "x", enabled=False).update())
    assert silent == ""
    def stopped_early():
        bar = progress.ProgressBar(10, "steps", redraw_seconds=0)
        bar.update()
        bar.close()
    _, text = captured(stopped_early)
    assert text.endswith("\n") and "1/10" in text.split("\r")[-1]
    print("ProgressBar: counts, times, close, disabled")


def test_bar_threads(progress):
    bar = progress.ProgressBar(400, "games", enabled=False)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: bar.update(), range(400)))
    assert bar.done == 400
    print("ProgressBar: 400 updates from 8 threads")


def test_notebook_bar_updates_one_display(progress):
    calls = []
    ipython = types.ModuleType('IPython')
    ipython.get_ipython = lambda: types.SimpleNamespace(kernel=object())
    display_module = types.ModuleType('IPython.display')
    display_module.HTML = lambda markup: markup
    display_module.display = lambda content, display_id: calls.append(
        ('display', display_id, content))
    display_module.update_display = lambda content, display_id: calls.append(
        ('update', display_id, content))

    with patch.dict(sys.modules, {'IPython': ipython,
                                  'IPython.display': display_module}):
        bar = progress.ProgressBar(2, 'rollouts', redraw_seconds=0,
                                   finish_on_total=False, notebook_display=True)
        bar.update(win_rate_vs_random='100%')
        bar.update(win_rate_vs_random='50%')
        bar.close()

    assert [kind for kind, _, _ in calls] == ['display', 'update', 'update']
    assert len({display_id for _, display_id, _ in calls}) == 1
    assert 'win rate vs random 50%' in calls[-1][2]
    assert 'done' in calls[-1][2]


def test_training_callback(code):
    callbacks, trainer = code.rl.callbacks, code.rl.trainer
    torch.manual_seed(0)
    observations = torch.randn(300, 5)
    actions = torch.randint(0, 3, (300,))
    policy = torch.nn.Linear(5, 3)
    history = {"train_accuracy": [], "validation_loss": []}

    def record_history(num_epochs):
        history["train_accuracy"].append(0.5)
        history["validation_loss"].append(1.25)

    show = callbacks.make_progress_callback(2, steps_per_epoch=3, history=history)
    _, text = captured(
        trainer.train_imitation_learning, policy, observations, actions, epochs=2,
        batch_size=100, epoch_callbacks=[record_history, show], step_callbacks=[show.step])
    last = text.split("\r")[-1]
    assert "6/6" in last and "done" in last and text.endswith("\n")
    assert "loss" in last and "epoch 2/2" in last
    assert "train accuracy 50.0%" in last and "validation loss 1.250" in last
    assert "epoch 2/2" in last and "epoch 2.000" not in last
    _, text = captured(lambda: [callbacks.make_progress_callback(3)(n) for n in (1, 2, 3)])
    assert "3/3" in text.split("\r")[-1]
    print("training progress: steps, loss, epoch, history metrics")


def test_episode_progress_shows_the_training_steps(code):
    """While a batch of episodes trains, the bar shows the epoch, the steps and the share past the clip."""
    show = code.rl.callbacks.make_episode_progress_callback(iterations=2, episodes_per_iteration=2)
    _, text = captured(lambda: show.step(3, 17, 0.12))
    assert "epoch 3" in text and "steps 17" in text and "past clip 12%" in text, text
    print("episode progress: epoch, steps and share past the clip during training")


def test_live_plot(code):
    """Outside a notebook the live plot does nothing; the drawing works with
    the numbers of a training that has just started."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    callbacks, utils = code.rl.callbacks, code.rl.utils
    step_losses, history = [2.0, 1.5], {}
    live = callbacks.make_live_plot_callback(step_losses, history, steps_per_epoch=4)
    _, text = captured(lambda: (live.step(1, 2.0), live(1)))
    assert text == "", "a live plot outside a notebook printed something"
    figure, axes = plt.subplots(1, 2)
    utils.draw_training(*axes, step_losses, history, steps_per_epoch=4)
    assert len(axes[0].lines) == 2  # no epoch yet: the steps and their mean only
    history.update(epoch=[1], train_loss=[1.4], validation_loss=[1.6],
                   train_accuracy=[0.4], validation_accuracy=[0.3])
    utils.draw_training(*axes, step_losses * 3, history, steps_per_epoch=4)
    assert len(axes[0].lines) == 4 and len(axes[1].lines) == 2
    plt.close(figure)

    # In a notebook the figure is redrawn after every epoch only, never during the steps.
    import IPython.display

    class Handle:
        def update(self, figure):
            pass

    draws = []
    saved = callbacks._in_notebook, utils.draw_training, IPython.display.display
    callbacks._in_notebook = lambda: True
    utils.draw_training = lambda *args, **kwargs: draws.append(1)
    IPython.display.display = lambda *args, **kwargs: Handle()
    try:
        live = callbacks.make_live_plot_callback(step_losses, history, steps_per_epoch=4)
        for step in range(1, 101):
            live.step(step, 1.0)
        assert draws == [], "the live plot was redrawn during the steps"
        live(1)
        live(2)
        assert len(draws) == 2, "the live plot was not redrawn after every epoch"
    finally:
        callbacks._in_notebook, utils.draw_training, IPython.display.display = saved
    print("live plot: silent outside a notebook, draws partial trainings, redraws after epochs only")


if __name__ == "__main__":
    go_env = load_go_env()
    code = sys.modules["rl_code"]
    progress = importlib.import_module("rl_code.progress")
    for name in ("rl.callbacks", "rl.trainer", "rl.utils"):
        importlib.import_module(f"rl_code.{name}")
    test_format_duration(progress)
    test_bar_counts_and_ends(progress)
    test_bar_threads(progress)
    test_notebook_bar_updates_one_display(progress)
    test_training_callback(code)
    test_episode_progress_shows_the_training_steps(code)
    test_live_plot(code)
    print("ALL OK")
