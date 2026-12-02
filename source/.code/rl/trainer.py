"""Training procedures, one function for every learning strategy."""

import math

import torch
from torch import nn


def train_imitation_learning(
    policy,
    observations,
    actions,
    epochs=10,
    batch_size=128,
    learning_rate=2.0e-3,
    seed=0,
    weight_decay=0.01,
    clip_norm=1.0,
    epoch_callbacks=(),
    max_steps=None,
    step_callbacks=(),
):
    """Train ``policy`` in place to repeat the actions of an expert.

    Given: the optimizer (AdamW with ``learning_rate`` and
    ``weight_decay``), the order of the batches and the sum of the losses.
    Your part, for every mini-batch:

        1. clear the gradients of the previous step
        2. logits of the batch, with the policy in training mode;
           then switch it back to evaluation mode
        3. loss: cross-entropy of the logits and the expert's actions,
           mean over the batch
        4. backpropagate the loss
        5. limit the norm of the gradient of all parameters to ``clip_norm``
        6. make a step of the optimizer

    Parameters
    ----------
    policy : torch.nn.Module
        Maps ``observations`` of shape ``(N, ...)`` to logits of shape
        ``(N, A)``.
    observations : torch.Tensor
        Observations the policy can read, first dimension ``N``.
    actions : numpy.ndarray or torch.Tensor
        Actions of the expert, integers of shape ``(N,)``.
    epochs : int
        Number of passes over the data.
    batch_size : int
        Mini-batch size. The last batch of an epoch may be smaller.
    learning_rate : float
        AdamW learning rate.
    seed : int
        Seed of the shuffling, so that two runs give the same loss history.
    weight_decay : float
        AdamW weight decay.
    clip_norm : float
        Maximal norm of the gradient. Clipping keeps one rare, badly predicted
        batch from ruining training.
    epoch_callbacks : sequence of callable
        Called in the given order as ``callback(num_epochs)`` after every
        epoch, where ``num_epochs`` counts the finished epochs (1, 2, ...).
    max_steps : int, optional
        Stop after this many optimization steps (mini-batches), also in the
        middle of an epoch; the loss of that last epoch is then the mean over
        its batches that were done. ``None`` means no limit. Short runs such
        as the unit tests use it.
    step_callbacks : sequence of callable
        Called in the given order as ``callback(num_steps, loss)`` after every
        optimization step, where ``num_steps`` counts the steps done (1, 2,
        ...) and ``loss`` is the loss of that batch, a float.

    Returns
    -------
    list of float
        Mean training loss of every epoch. Every batch is weighted by its
        size.

    Raises
    ------
    ValueError
        If ``max_steps`` is not positive.
    """
    targets = torch.as_tensor(actions).long()
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")
    generator = torch.Generator().manual_seed(seed)
    num_samples = len(observations)
    epoch_losses = []

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    num_steps = 0
    for epoch in range(epochs):
        order = torch.randperm(num_samples, generator=generator)
        total_loss = 0.0
        num_seen = 0
        for start in range(0, num_samples, batch_size):
            if max_steps is not None and num_steps >= max_steps:
                break
            indices = order[start:start + batch_size]
            # Placeholder until the step is written: no loss.
            loss = torch.full((), float("nan"))
            ## YOUR CODE HERE
            # -- start --
            optimizer.zero_grad()
            policy.train()
            logits = policy(observations[indices])
            policy.eval()
            loss = nn.functional.cross_entropy(logits, targets[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_norm=clip_norm)
            optimizer.step()
            # -- end --
            total_loss += loss.item() * len(indices)
            num_seen += len(indices)
            num_steps += 1
            for callback in step_callbacks:
                callback(num_steps, loss.item())
        epoch_losses.append(total_loss / num_seen)
        for callback in epoch_callbacks:
            callback(epoch + 1)
        if max_steps is not None and num_steps >= max_steps:
            break
    return epoch_losses
