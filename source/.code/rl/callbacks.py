"""Callbacks for the training loops of ``rl.trainer``."""

import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import swa_utils

from ..progress import ProgressBar
from . import tasks, utils


def at_epoch_end(epoch_callback, steps_per_epoch):
    """Turn an epoch callback into a step callback of ``rl.trainer.train``.

    The training loop calls its callbacks after every step as
    ``callback(step, loss)``. The callbacks of this module, such as the
    snapshots and the progress bar, work with epochs. The returned function
    calls ``epoch_callback(num_epochs)`` once, after the last step of every
    epoch, and does nothing after the other steps.

    Parameters
    ----------
    epoch_callback : callable
        Function of ``num_epochs``, the number of finished epochs (1, 2, ...).
    steps_per_epoch : int
        Number of steps in one epoch, including the last, smaller batch.

    Returns
    -------
    callable
        Function of ``(step, loss)`` to pass to ``rl.trainer.train``.
    """
    def call_at_epoch_end(step, loss):
        if step % steps_per_epoch == 0:
            epoch_callback(step // steps_per_epoch)

    return call_at_epoch_end


def _cpu_copy(policy):
    """A deep copy of ``policy`` on the CPU: snapshots are kept and games are played there.

    The policy itself stays where it is, on the training device.
    """
    return copy.deepcopy(policy).to("cpu")


def make_snapshot_callback(policy, snapshots, every):
    """Build an ``epoch_callback`` that keeps copies of the policy.

    The copies let us test the agent after 10, 20, ... epochs of one single
    training run, instead of training again for every length.

    Parameters
    ----------
    policy : torch.nn.Module
        The policy that is being trained.
    snapshots : dict
        Filled in place: ``snapshots[num_epochs]`` is a deep copy of ``policy``
        on the CPU, ready to play games, whatever device the training uses.
    every : int
        Keep a copy after every ``every`` epochs.

    Returns
    -------
    callable
        Function of ``num_epochs``, one of the ``epoch_callbacks`` of
        ``rl.trainer.train_imitation_learning``; also one of the
        ``iteration_callbacks`` of ``rl.policy_gradient`` and
        ``rl.actor_critic`` (then it counts iterations).
    """
    def keep_snapshot(num_epochs, *numbers):
        # The numbers of an iteration callback (mean return, loss) are not needed.
        if num_epochs % every == 0:
            snapshots[num_epochs] = _cpu_copy(policy)

    return keep_snapshot


def make_best_model_callback(policy, score, every=1, history=None):
    """Build an ``epoch_callback`` that keeps only the best weights of the policy.

    Every ``every`` epochs a CPU copy of the policy is scored with
    ``score(copy)``, for example the reward of validation games (games run on
    the CPU, the policy stays on the training device); a higher score is better. Only the
    weights with the highest score so far are kept, one copy in total. After
    the training, ``restore()`` puts them back into ``policy``, so the trained
    policy is the best one, not the last one. When two scores are equal, the
    earlier weights stay.

    Parameters
    ----------
    policy : torch.nn.Module
        The policy that is being trained.
    score : callable
        Function of the policy that returns a number, higher is better. It is
        called with the policy in eval mode, which stays so afterwards.
    every : int
        Score the policy after every ``every`` epochs.
    history : dict, optional
        Filled in place: lists ``"score_epoch"`` and ``"score"``, one entry
        per scoring.

    Returns
    -------
    callable
        Function of ``num_epochs``, one of the ``epoch_callbacks`` of
        ``rl.trainer.train_imitation_learning``; also one of the
        ``iteration_callbacks`` of ``rl.policy_gradient`` and
        ``rl.actor_critic`` (then it counts iterations). Its attribute
        ``best`` is a dict with ``"score"`` and ``"epoch"`` of the kept
        weights (``None`` before the first scoring), and ``restore()`` loads
        them into ``policy`` and returns their epoch.

    Examples
    --------
    >>> keep_best = make_best_model_callback(policy, score=validation_reward, every=5)
    >>> train_imitation_learning(policy, ..., epoch_callbacks=[keep_best])
    >>> keep_best.restore()  # the policy now has the weights of the best epoch
    10
    """
    best = {"score": None, "epoch": None}
    best_weights = {}
    if history is not None:
        history.setdefault("score_epoch", [])
        history.setdefault("score", [])

    def keep_best(num_epochs, *numbers):
        # The numbers of an iteration callback (mean return, loss) are not needed.
        if num_epochs % every != 0:
            return
        # The games of the score run on the CPU; the policy stays on the training device.
        candidate = _cpu_copy(policy)
        candidate.eval()
        value = float(score(candidate))
        if history is not None:
            history["score_epoch"].append(num_epochs)
            history["score"].append(value)
        if best["score"] is None or value > best["score"]:
            best["score"], best["epoch"] = value, num_epochs
            best_weights["state"] = candidate.state_dict()

    def restore():
        if "state" not in best_weights:
            raise RuntimeError("No weights kept yet: the policy was never scored.")
        policy.load_state_dict(best_weights["state"])
        policy.eval()
        return best["epoch"]

    keep_best.best = best
    keep_best.restore = restore
    return keep_best


def make_ema_callback(policy, decay=0.9):
    """Build an ``epoch_callback`` that keeps a moving average of the weights.

    After every epoch the average is updated as
    ``average = decay * average + (1 - decay) * weights``. The first epoch
    sets the average to the weights. The average forgets old epochs, so it is
    smoother than the weights of the last epoch, which jump from batch to batch.
    The buffers, such as the running statistics of batch normalization, are
    averaged in the same way.

    Parameters
    ----------
    policy : torch.nn.Module
        The policy that is being trained.
    decay : float
        Weight of the old average, between 0 and 1. The average looks back for
        about ``1 / (1 - decay)`` epochs; the callback works once per epoch,
        not once per batch, so the useful values are small, such as 0.8 to 0.95.

    Returns
    -------
    tuple
        ``(update_average, averaged_policy)``. Pass ``update_average`` in the
        ``epoch_callbacks`` of ``rl.trainer.train_imitation_learning``.
        ``averaged_policy`` is a module that is called like ``policy``, but
        uses the averaged weights.
    """
    averaged_policy = swa_utils.AveragedModel(
        policy,
        multi_avg_fn=swa_utils.get_ema_multi_avg_fn(decay),
        use_buffers=True,
    )

    def update_average(num_epochs):
        # The average lives on the CPU, where the policy was when it was built.
        averaged_policy.update_parameters(_cpu_copy(policy))

    return update_average, averaged_policy


def make_progress_callback(epochs, steps_per_epoch=None, history=None, width=20):
    """Build an ``epoch_callback`` that shows a progress bar of the training.

    The bar shows the work done, the elapsed time, the time that is left and
    the clock time when the training ends (estimated from the speed so far),
    and the numbers of the training:

    - with ``steps_per_epoch``, the bar advances with every optimization step
      through the ``step`` attribute of the returned function (a
      ``step_callback``) and shows the mean loss of the current epoch;
    - with ``history`` (the dictionary that ``make_validation_callback``
      fills), it shows the last loss and accuracy on the training and on the
      validation data after every epoch. Put this callback after the
      validation callback, so that the numbers are new.

    Without them it advances by epochs.

    Parameters
    ----------
    epochs : int
        Total number of epochs of the training, the same as in
        ``rl.trainer.train_imitation_learning``.
    steps_per_epoch : int, optional
        Optimization steps of one epoch: ``ceil(len(observations) / batch_size)``.
    history : dict, optional
        Lists of numbers per epoch, e.g. ``"train_loss"`` and
        ``"validation_accuracy"``; a key ending with ``accuracy`` is shown in
        percent.
    width : int
        Number of characters of the bar.

    Returns
    -------
    callable
        Function of ``num_epochs``, one of the ``epoch_callbacks`` of
        ``rl.trainer.train_imitation_learning``; its attribute ``step``, a
        function of ``(num_steps, loss)``, is one of the ``step_callbacks``.
        The clock starts when this function is built, so build it right
        before the training.

    Examples
    --------
    >>> show_progress = make_progress_callback(EPOCHS, steps_per_epoch=1053, history=history)
    >>> train_imitation_learning(..., epoch_callbacks=[validate, show_progress],
    ...                          step_callbacks=[show_progress.step])
    """
    by_steps = steps_per_epoch is not None
    total = epochs * steps_per_epoch if by_steps else epochs
    # With steps, the line ends after the last epoch callback: then its numbers are known.
    bar = ProgressBar(total, "training", width=width, finish_on_total=not by_steps)
    epoch_losses = []

    def history_metrics():
        metrics = {}
        for key, values in (history or {}).items():
            if values and key != "epoch":  # the epoch is shown as "epoch 3/10"
                value = values[-1]
                metrics[key] = f"{value:.1%}" if key.endswith("accuracy") else f"{value:.3f}"
        return metrics

    def show_progress(num_epochs):
        epoch_losses.clear()
        metrics = {"epoch": f"{num_epochs}/{epochs}", **history_metrics()}
        if by_steps:
            bar.set_metrics(**metrics)
            if num_epochs == epochs:
                bar.close()
        else:
            bar.update(**metrics)

    def step(num_steps, loss):
        epoch_losses.append(loss)
        bar.update(loss=f"{np.mean(epoch_losses):.3f}")

    show_progress.step = step
    return show_progress


def _in_notebook():
    """Whether the code runs in a Jupyter kernel (where figures can be updated)."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and "IPKernelApp" in shell.config


def make_live_plot_callback(step_losses, history, steps_per_epoch=None):
    """Build an ``epoch_callback`` that shows the curves of the training live.

    One figure in the notebook (the curves of ``rl.utils.plot_training``: the
    loss of every step, and the loss and the accuracy on the training and on
    the validation data after every epoch) is redrawn in place after every
    epoch, and only then: redrawing it during the steps sends a new picture to
    the notebook every few seconds, which slows long trainings down. Outside a
    notebook nothing is shown.

    Parameters
    ----------
    step_losses : list of float
        Filled by ``make_loss_recorder``; put that recorder before ``step`` in
        the ``step_callbacks``.
    history : dict
        Filled by ``make_validation_callback``; put that callback before this
        one in the ``epoch_callbacks``.
    steps_per_epoch : int, optional
        Optimization steps of one epoch, to place the epochs on the step axis
        before the training ends.

    Returns
    -------
    callable
        Function of ``num_epochs``, one of the ``epoch_callbacks``. Its
        attribute ``step``, a function of ``(num_steps, loss)``, does nothing;
        notebooks that pass it among the ``step_callbacks`` keep working.

    Examples
    --------
    >>> live = make_live_plot_callback(step_losses, history, steps_per_epoch=1053)
    >>> train_imitation_learning(..., epoch_callbacks=[validate, live],
    ...                          step_callbacks=[make_loss_recorder(step_losses)])
    """
    enabled = _in_notebook()
    state = {"figure": None, "handle": None}

    def redraw():
        if not enabled:
            return
        from IPython.display import display  # only in a notebook

        if state["figure"] is None:
            state["figure"], state["axes"] = plt.subplots(1, 2, figsize=(12, 4))
            # The figure is shown through the display handle only, not again
            # at the end of the cell.
            plt.close(state["figure"])
        utils.draw_training(*state["axes"], step_losses, history, steps_per_epoch)
        state["figure"].tight_layout()
        if state["handle"] is None:
            state["handle"] = display(state["figure"], display_id=True)
        else:
            state["handle"].update(state["figure"])

    def show(num_epochs):
        redraw()

    def step(num_steps, loss):
        pass

    show.step = step
    return show


def combine_callbacks(*callbacks):
    """Build an ``epoch_callback`` that calls several callbacks in order.

    ``rl.trainer.train_imitation_learning`` takes a list of callbacks, so this
    is only needed to pass several callbacks as one function.

    Parameters
    ----------
    *callbacks : callable
        Functions of ``num_epochs``.

    Returns
    -------
    callable
        Function of ``num_epochs`` that calls every callback with it.
    """
    def call_all(num_epochs):
        for callback in callbacks:
            callback(num_epochs)

    return call_all


def make_loss_recorder(losses):
    """Build a ``step_callback`` that keeps the loss of every optimization step.

    Parameters
    ----------
    losses : list
        Filled in place: the loss of every step, in order.

    Returns
    -------
    callable
        Function of ``(num_steps, loss)``, one of the ``step_callbacks`` of
        ``rl.trainer.train_imitation_learning``.
    """
    def record_loss(num_steps, loss):
        losses.append(loss)

    return record_loss


def _loss_and_accuracy(policy, observations, actions, batch_size=2048):
    """Mean cross-entropy and accuracy, in eval mode and without gradients.

    Every batch moves to the device of ``policy``, so that the evaluation runs
    on the device of the training (the GPU, if the training uses one).
    """
    policy.eval()
    device = next(policy.parameters()).device
    targets = torch.as_tensor(actions).long()
    total_loss, num_correct = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(targets), batch_size):
            batch = observations[start:start + batch_size]
            if batch.dtype == torch.float64 and device.type == "mps":
                batch = batch.float()  # the Apple GPU has no float64
            logits = policy(batch.to(device))
            batch_targets = targets[start:start + batch_size].to(device)
            total_loss += torch.nn.functional.cross_entropy(
                logits, batch_targets, reduction="sum").item()
            num_correct += int((logits.argmax(dim=-1) == batch_targets).sum())
    return total_loss / len(targets), num_correct / len(targets)


def make_validation_callback(policy, train_data, validation_data, history):
    """Build an ``epoch_callback`` that compares training and validation data.

    After every epoch, the loss (the same cross-entropy the training uses) and
    the accuracy are measured on both sets with the same weights, frozen and
    in eval mode. So the two are comparable point to point, unlike the mean
    loss the training returns, which mixes the weights of a whole epoch and
    the training mode of batch normalization.

    Parameters
    ----------
    policy : torch.nn.Module
        The policy that is being trained.
    train_data, validation_data : tuple
        ``(observations, actions)`` of the demonstrations it trains on and of
        the held-out ones.
    history : dict
        Filled in place: lists ``"epoch"``, ``"train_loss"``,
        ``"validation_loss"``, ``"train_accuracy"`` and
        ``"validation_accuracy"``, one entry per epoch.

    Returns
    -------
    callable
        Function of ``num_epochs``, one of the ``epoch_callbacks`` of
        ``rl.trainer.train_imitation_learning``.
    """
    for key in ("epoch", "train_loss", "validation_loss",
                "train_accuracy", "validation_accuracy"):
        history.setdefault(key, [])

    def validate(num_epochs):
        train_loss, train_accuracy = _loss_and_accuracy(policy, *train_data)
        validation_loss, validation_accuracy = _loss_and_accuracy(
            policy, *validation_data)
        history["epoch"].append(num_epochs)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)

    return validate


def make_history_recorder(history):
    """Build an iteration_callback that keeps the numbers of every iteration.

    For the trainings of rl.policy_gradient and rl.actor_critic.

    Parameters
    ----------
    history : dict
        Filled in place: history["mean_return"] and history["loss"]
        get one number per iteration.

    Returns
    -------
    callable
        Function of (num_iterations, mean_return, loss).
    """
    history.setdefault("mean_return", [])
    history.setdefault("loss", [])

    def record(num_iterations, mean_return, loss):
        history["mean_return"].append(mean_return)
        history["loss"].append(loss)

    return record


def make_episode_progress_callback(iterations, episodes_per_iteration, width=20):
    """Build an iteration_callback that shows a progress bar of the episodes.

    For the trainings of rl.policy_gradient and rl.actor_critic. The
    bar advances with every episode through the episode attribute of the
    returned function (an episode_callback) and shows the time left, the
    mean return of the last episodes_per_iteration episodes, the
    iteration and the loss of its step. While the policy trains on a batch
    of episodes, the step attribute (a step_callback of
    ``rl.policy_gradient.train_off_policy``) shows the epoch, the
    mini-batch steps so far and the share of actions past the clip, so
    that a long training on one batch is visible.

    Parameters
    ----------
    iterations, episodes_per_iteration : int
        As in the training.
    width : int
        Number of characters of the bar.

    Returns
    -------
    callable
        Function of (num_iterations, mean_return, loss), one of the
        iteration_callbacks; its attribute episode, a function of
        (num_episodes, episode_return), is one of the
        episode_callbacks; its attribute step, a function of
        (epoch, num_steps, clipped_share), is one of the step_callbacks.
        Build it right before the training: the clock starts then.

    Examples
    --------
    >>> show_progress = make_episode_progress_callback(100, 16)
    >>> train_off_policy(..., iteration_callbacks=[show_progress],
    ...                  episode_callbacks=[show_progress.episode],
    ...                  step_callbacks=[show_progress.step])
    """
    bar = ProgressBar(iterations * episodes_per_iteration, "training episodes",
                      width=width, finish_on_total=False)
    recent_returns = []

    def show_progress(num_iterations, mean_return, loss):
        bar.set_metrics(iteration=f"{num_iterations}/{iterations}", loss=f"{loss:.3f}")
        if num_iterations == iterations:
            bar.close()

    def episode(num_episodes, episode_return):
        recent_returns.append(episode_return)
        del recent_returns[:-episodes_per_iteration]
        bar.update(mean_return=f"{np.mean(recent_returns):.3f}")

    def step(epoch, num_steps, clipped_share):
        # No episode is played during the training: the bar only redraws its metrics.
        bar.update(advance=0, epoch=f"{epoch}", steps=f"{num_steps}", past_clip=f"{clipped_share:.0%}")

    show_progress.episode = episode
    show_progress.step = step
    return show_progress


def make_live_return_plot_callback(history, iterations, every_seconds=5.0):
    """Build an iteration_callback that shows the curves of the training live.

    One figure in the notebook (the curves of rl.utils.plot_returns: the
    mean return and the loss of every iteration) is redrawn in place at most
    every every_seconds and after the last iteration. Outside a notebook
    nothing is shown.

    Parameters
    ----------
    history : dict
        Filled by make_history_recorder; put that recorder before this
        callback in the iteration_callbacks.
    every_seconds : float
        Minimal time between two redraws.

    Returns
    -------
    callable
        Function of (num_iterations, mean_return, loss).
    """
    enabled = _in_notebook()
    state = {"figure": None, "handle": None, "last_draw": -float("inf")}

    def show(num_iterations, mean_return, loss):
        is_due = (time.monotonic() - state["last_draw"] >= every_seconds
                  or num_iterations == iterations)
        if not enabled or not is_due:
            return
        from IPython.display import display  # only in a notebook

        if state["figure"] is None:
            state["figure"], state["axes"] = plt.subplots(1, 2, figsize=(12, 4))
            plt.close(state["figure"])  # shown through the display handle only
        utils.draw_returns(*state["axes"], history)
        state["figure"].tight_layout()
        if state["handle"] is None:
            state["handle"] = display(state["figure"], display_id=True)
        else:
            state["handle"].update(state["figure"])
        state["last_draw"] = time.monotonic()
    return show


def make_crafter_batch_plot_callback(eval_seeds, seed):
    """Plot Crafter evaluation after each rollout batch.

    - Evaluate on ``eval_seeds`` with a fresh Crafter task.
    - Keep one line for mean return and one for mean goals reached.
    - Update the same notebook figure after every call.

    Parameters
    ----------
    eval_seeds : sequence of int
        Fixed world seeds for every evaluation.
    seed : int
        Seed passed to the evaluation policy sampler.

    Returns
    -------
    callable
        Function of ``(policy, batch_number, epochs)`` for
        ``train_proximal_policy_gradient(training_batch_callback=...)``.
    """
    figure, (return_ax, goal_ax) = plt.subplots(1, 2, figsize=(11, 4))
    return_line, = return_ax.plot([], [], marker='.')
    goal_line, = goal_ax.plot([], [], marker='.')
    return_ax.set(xlabel='Rollout batch', ylabel='Mean episode return')
    goal_ax.set(xlabel='Rollout batch', ylabel='Mean goals reached')
    for ax in (return_ax, goal_ax):
        ax.grid(alpha=0.3)
    returns, goals = [], []
    state = {'handle': None}

    def plot_batch_results(current_policy, batch_number, epochs):
        from IPython.display import display

        result = tasks.evaluate(tasks.CrafterTask(), current_policy,
                                eval_seeds, seed=seed, show_progress=False)
        returns.append(result['mean_return'])
        goals.append(result['mean_goals'])
        batch_numbers = np.arange(1, len(returns) + 1)
        return_line.set_data(batch_numbers, returns)
        goal_line.set_data(batch_numbers, goals)
        for ax in (return_ax, goal_ax):
            ax.relim()
            ax.autoscale_view()
        figure.suptitle(f'Batch {batch_number}, {epochs} training epochs')
        figure.tight_layout()
        if state['handle'] is None:
            state['handle'] = display(figure, display_id=True)
            plt.close(figure)
        else:
            state['handle'].update(figure)

    return plot_batch_results


class ProximalTrainingReporter:
    """Keep PPO progress and history outside the policy-training exercise."""

    def __init__(self, task, iterations, rollouts_per_iteration, epochs,
                 opponents, show_progress, rollout_callback=None,
                 training_callback=None):
        self.history = {name: [] for name in
                        ('mean_return', 'deviation', 'epochs', 'loss', 'gradient_steps')}
        self.epochs = epochs
        self.total_rollouts = iterations * rollouts_per_iteration
        self.is_go = isinstance(task, tasks.GoTask)
        self.rollout_callback = rollout_callback
        self.training_callback = training_callback
        self.opponent_metrics = {
            f"{tasks._opponent_label(opponent).replace(' ', '_')}_win_rate": '-'
            for opponent in opponents if self.is_go
        }
        self.bar = ProgressBar(self.total_rollouts, 'rollouts',
                               enabled=show_progress, finish_on_total=False,
                               notebook_display=True, multiline=True)
        self.bar.set_metrics(batch='-', reuse='-', clipped='-',
                             results_for='-', rollouts_left=self.total_rollouts)
        self.bar.set_metrics(**({'win_rate_vs_pool': '-'} if self.is_go
                                else {'mean_return': '-'}))
        self.bar.set_metrics(**self.opponent_metrics)

    def start_batch(self, batch_number, iterations):
        self.batch_wins = 0
        self.batch_games = 0
        self.batch_return = 0.0
        self.opponent_results = {}
        self.bar.set_metrics(batch=f'{batch_number}/{iterations}',
                             reuse=f'0/{self.epochs}', **self.opponent_metrics)

    def record_rollout(self, num_rollouts, rollout):
        episode_return = float(rollout['rewards'].sum())
        self.batch_games += 1
        self.batch_return += episode_return
        if not self.is_go:
            self.bar.update(mean_return=f'{self.batch_return / self.batch_games:.2f} '
                                        f'({self.batch_games} episodes)',
                            rollouts_left=self.total_rollouts - num_rollouts)
            return
        self.batch_wins += episode_return > 0
        opponent = rollout.get('opponent', 'random')
        result = self.opponent_results.setdefault(opponent, [0, 0])
        result[0] += episode_return > 0
        result[1] += 1
        key = f"{opponent.replace(' ', '_')}_win_rate"
        self.bar.update(
            win_rate_vs_pool=f'{self.batch_wins / self.batch_games:.0%} '
                             f'({self.batch_games} games)',
            rollouts_left=self.total_rollouts - num_rollouts,
            **{key: f'{result[0] / result[1]:.0%} ({result[1]} games)'})

    def after_rollouts(self, rollouts, batch_number):
        if self.rollout_callback is not None and rollouts:
            self.rollout_callback(rollouts, batch_number)

    def finish_batch(self, policy, rollouts, fit, loader, batch_number, iterations):
        losses = [] if fit is None else fit['train_loss']['proximal']
        clipped = [] if fit is None else fit['valid_metrics']['clipped_share']
        self.history['mean_return'].append(
            tasks.mean_return(rollouts) if rollouts else 0.0)
        self.history['deviation'].append(clipped[-1] if clipped else 1.0)
        self.history['epochs'].append(len(losses))
        self.history['loss'].append(losses[-1] if losses else 0.0)
        self.history['gradient_steps'].append(
            len(losses) * len(loader) if loader is not None else 0)
        self.bar.update(advance=0, reuse=f'{len(losses)}/{self.epochs}',
                        clipped=f'{self.history["deviation"][-1]:.0%}',
                        results_for=f'{batch_number}/{iterations}')
        if self.training_callback is not None and rollouts:
            self.training_callback(policy, batch_number, len(losses))

    def close(self):
        self.bar.close()
