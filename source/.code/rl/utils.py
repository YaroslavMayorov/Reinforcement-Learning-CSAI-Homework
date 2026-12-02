"""Helpers shared by the lessons: turning observations into network inputs."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


def encode_board(grid, num_classes):
    """Turn a grid of class labels into one binary image per class.

    A network cannot use labels such as ``0, 1, 2`` as numbers: label 2 is not
    "twice" label 1. One binary plane per class removes this problem.

    Parameters
    ----------
    grid : numpy.ndarray or torch.Tensor
        Integer labels of shape ``(N, H, W)``, values ``0 .. num_classes - 1``.
    num_classes : int
        Number of different labels.

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, num_classes, H, W)``; plane ``c`` is 1
        where the label equals ``c``.
    """
    labels = torch.as_tensor(grid).long()
    planes = nn.functional.one_hot(labels, num_classes=num_classes).float()
    # one_hot puts the classes last; convolutions want them right after N.
    return planes.permute(0, 3, 1, 2)


def sample_action(logits, T=1.0):
    """Sample an action from the distribution ``softmax(logits / T)``.

    In case the T <= 0, selects the action with the highest logit.
    In other cases, calculates probabilities and samples from them using
    torch.multinomial.

    Parameters
    ----------
    logits : numpy.ndarray or torch.Tensor
        Unnormalized log-probabilities of the actions, shape ``(num_actions,)``.
        An action that must never be chosen (for example an illegal move) gets
        the logit ``-inf``; the caller sets it before the call.
    T : float
        Temperature. T <= 0 takes the action with the highest logit.

    Returns
    -------
    int
        Index of the chosen action.
    """
    ## YOUR CODE HERE
    # Implement the sampling procedure below
    action = 0
    # -- start --
    logits = torch.as_tensor(logits).float()
    if T <= 0:
        return int(logits.argmax())
    probabilities = torch.softmax(logits / T, dim=-1)
    action = int(torch.multinomial(probabilities, num_samples=1))
    # -- end --
    return action


def accuracy(policy, inputs, actions, batch_size=2048):
    """Share of demonstrations on which the policy picks the expert's action.

    The inputs go through the policy in batches: all at once would need
    memory in proportion to their number (about 12 GB for 135000 Go boards).

    Parameters
    ----------
    policy : torch.nn.Module
        Maps encoded observations to logits.
    inputs : torch.Tensor
        Already encoded observations, shape ``(N, ...)``.
    actions : numpy.ndarray or torch.Tensor
        Expert actions, shape ``(N,)``.
    batch_size : int
        Inputs per forward pass.

    Returns
    -------
    float
        Accuracy between 0 and 1.
    """
    targets = torch.as_tensor(actions)
    num_correct = 0
    with torch.no_grad():
        for start in range(0, len(targets), batch_size):
            predicted = policy(inputs[start:start + batch_size]).argmax(dim=-1)
            num_correct += int((predicted == targets[start:start + batch_size]).sum())
    return num_correct / len(targets)


def plot_losses(losses):
    """Plot the mean loss of every epoch on a logarithmic axis.

    Parameters
    ----------
    losses : list of float
        Output of ``rl.trainer.train_imitation_learning``.
    """
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.plot(range(1, len(losses) + 1), losses, marker="o")
    axis.set_yscale("log")
    axis.set_xlabel("epoch")
    axis.set_ylabel("mean loss")
    axis.set_title("Loss during training")
    plt.show()


def split_by_games(games, validation_share, seed):
    """Split demonstrations into training and validation by whole games.

    All steps of a game go to the same side, so the validation games are never
    seen in training: neighbouring steps of one game are almost the same
    situation, and splitting step by step would let the validation data leak
    into the training data.

    Parameters
    ----------
    games : numpy.ndarray
        Game of every step, integers of shape ``(N,)``.
    validation_share : float
        Share of the games kept for validation, between 0 and 1.
    seed : int
        Seed of the choice of the validation games.

    Returns
    -------
    tuple of numpy.ndarray
        ``(train_indices, validation_indices)``: indices of the steps.
    """
    games = np.asarray(games)
    all_games = np.unique(games)
    num_validation = max(1, round(validation_share * len(all_games)))
    validation_games = np.random.default_rng(seed).choice(
        all_games, size=num_validation, replace=False)
    is_validation = np.isin(games, validation_games)
    return np.flatnonzero(~is_validation), np.flatnonzero(is_validation)


def draw_training(loss_axis, accuracy_axis, step_losses, history, steps_per_epoch=None):
    """Draw the curves of ``plot_training`` into two axes (cleared first).

    Works during the training too: before the first epoch only the loss of
    the steps is drawn.

    Parameters
    ----------
    loss_axis, accuracy_axis : matplotlib.axes.Axes
        Where to draw the loss and the accuracy.
    step_losses : list of float
        From ``rl.callbacks.make_loss_recorder``.
    history : dict
        From ``rl.callbacks.make_validation_callback``; may be empty.
    steps_per_epoch : float, optional
        Optimization steps of one epoch; by default computed from
        ``step_losses`` and the epochs of ``history``.
    """
    loss_axis.clear()
    accuracy_axis.clear()
    epochs = history.get("epoch", [])
    if steps_per_epoch is None:
        steps_per_epoch = len(step_losses) / epochs[-1] if epochs else max(len(step_losses), 1)
    window = max(1, int(steps_per_epoch) // 4)

    if step_losses:
        loss_axis.plot(range(1, len(step_losses) + 1), step_losses, color="C0",
                       alpha=0.25, label="every step")
    if len(step_losses) >= window:
        smooth = np.convolve(step_losses, np.ones(window) / window, mode="valid")
        loss_axis.plot(range(window, len(step_losses) + 1), smooth, color="C0",
                       label=f"every step, mean of {window}")
    if epochs:
        epoch_steps = [epoch * steps_per_epoch for epoch in epochs]
        loss_axis.plot(epoch_steps, history["train_loss"], "o-", color="C1",
                       label="training data, after the epoch")
        loss_axis.plot(epoch_steps, history["validation_loss"], "o-", color="C2",
                       label="validation data, after the epoch")
        accuracy_axis.plot(epochs, history["train_accuracy"], "o-",
                           color="C1", label="training data")
        accuracy_axis.plot(epochs, history["validation_accuracy"], "o-",
                           color="C2", label="validation data")
        accuracy_axis.legend()
    if step_losses:
        loss_axis.set_yscale("log")
        loss_axis.legend()
    loss_axis.set_xlabel("optimization step")
    loss_axis.set_ylabel("loss")
    loss_axis.set_title("Loss")
    accuracy_axis.set_xlabel("epoch")
    accuracy_axis.set_ylabel("accuracy")
    accuracy_axis.set_title("Repeats the expert")


def plot_training(step_losses, history):
    """Plot the loss of every step and the validation of every epoch.

    Left: the loss of every optimization step (light), its moving average,
    and the loss on the training and the validation data after every epoch.
    Right: the accuracy on both after every epoch.

    Parameters
    ----------
    step_losses : list of float
        From ``rl.callbacks.make_loss_recorder``.
    history : dict
        From ``rl.callbacks.make_validation_callback``.
    """
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))
    draw_training(loss_axis, accuracy_axis, step_losses, history)
    plt.show()


def mask_logits(logits, legal_masks):
    """Logits in which the illegal actions get a very low value.

    A large negative number, not ``-inf``: ``softmax`` then gives these
    actions the probability 0 and ``log_softmax`` stays finite, so that sums
    such as the entropy do not become ``nan``.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(N, num_actions)``.
    legal_masks : torch.Tensor or numpy.ndarray or None
        Boolean, shape ``(N, num_actions)``, ``True`` for a legal action;
        ``None`` if every action is legal (then ``logits`` is returned).

    Returns
    -------
    torch.Tensor
        Shape ``(N, num_actions)``.
    """
    if legal_masks is None:
        return logits
    legal_masks = torch.as_tensor(legal_masks, dtype=torch.bool)
    return logits.masked_fill(~legal_masks, ILLEGAL_LOGIT)


# Logit of an illegal action in ``mask_logits``: exp(-1e9) is exactly 0.
ILLEGAL_LOGIT = -1e9


def draw_returns(return_axis, loss_axis, history):
    """Draw the curves of ``plot_returns`` into two axes (cleared first).

    Parameters
    ----------
    return_axis, loss_axis : matplotlib.axes.Axes
        Where to draw the mean return and the loss.
    history : dict
        From ``rl.callbacks.make_history_recorder``; may be empty.
    """
    return_axis.clear()
    loss_axis.clear()
    returns, losses = history.get("mean_return", []), history.get("loss", [])
    iterations = np.arange(1, len(returns) + 1)
    window = max(1, len(returns) // 10)
    if len(returns):
        return_axis.plot(iterations, returns, color="C0", alpha=0.3, label="every iteration")
        loss_axis.plot(iterations, losses, color="C1", alpha=0.3, label="every iteration")
    if window > 1:
        kernel = np.ones(window) / window
        return_axis.plot(iterations[window - 1:], np.convolve(returns, kernel, mode="valid"),
                         color="C0", label=f"mean of {window}")
        loss_axis.plot(iterations[window - 1:], np.convolve(losses, kernel, mode="valid"),
                       color="C1", label=f"mean of {window}")
    for axis, name in ((return_axis, "mean return of the episodes"), (loss_axis, "loss")):
        axis.set_xlabel("iteration")
        axis.set_ylabel(name)
        if len(returns):
            axis.legend()
    return_axis.set_title("Return")
    loss_axis.set_title("Loss of the step")


def plot_returns(history):
    """Plot the mean return and the loss of every training iteration.

    Light: every iteration; dark: the moving mean of a tenth of them.

    Parameters
    ----------
    history : dict
        From ``rl.callbacks.make_history_recorder``.
    """
    figure, (return_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 4))
    draw_returns(return_axis, loss_axis, history)
    plt.show()
