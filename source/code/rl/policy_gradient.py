"""Process policy rollouts into action-level training data."""

import numpy as np
import torch
from torch import nn

from . import callbacks, tasks, train_loop, utils


def process_rollouts(
        rollouts,
        gamma=1.0,
        bias_correction=True):
    """Make an action-level dataset from finished policy rollouts.

    Input fields (one entry per action)
    -----------------------------------
    - ``observations``: states before the actions.
    - ``actions``: actions chosen in those states.
    - ``rewards``: rewards received after those actions.
    - ``log_probabilities``: log probabilities under the sampling policy.
    - ``legal_masks``: actions allowed in each state, or ``None`` when all
      actions are allowed.

    Processing steps
    ----------------
    1. Work backwards within each rollout: ``G_T = 0`` and
       ``G_t = r_t + gamma * G_(t+1)``.
    2. Append the rollout fields in their original order, one row per action.
    3. If ``bias_correction`` is true, subtract the mean ``G_t`` across all
       actions from every ``G_t``. Longer rollouts contribute more rows.
    4. Keep log probabilities separate from rewards for the policy loss.

    Parameters
    ----------
    rollouts : sequence of dict
        Finished rollouts. Every field has one value per action.
    gamma : float
        Discount factor applied to later rewards.
    bias_correction : bool
        Whether to subtract the mean discounted return of all actions.

    Returns
    -------
    dict
        - ``observations``: boards in rollout order, preserving Go features.
        - ``actions``, ``log_probabilities``: combined arrays.
        - ``legal_masks``: combined masks, or ``None`` if absent.
        - ``rewards``: ``G_t``, optionally centered across the whole batch.

    Examples
    --------
    >>> rollout = {"observations": [0, 1], "actions": [1, 0],
    ...            "rewards": [0.0, 2.0], "log_probabilities": [-0.7, -0.5],
    ...            "legal_masks": [[True, True], [True, False]]}
    >>> process_rollouts([rollout], gamma=0.5)["rewards"]
    array([-0.5,  0.5])
    """
    observations = []
    actions = []
    log_probabilities = []
    legal_masks = []
    rewards = []

    for rollout in rollouts:
        # 1. Compute discounted returns backwards
        returns = []
        G = 0.0

        for reward in reversed(rollout["rewards"]):
            G = reward + gamma * G
            returns.append(G)

        returns.reverse()

        # 2. Combine rollout data in original order
        observations.extend(rollout["observations"])
        actions.extend(rollout["actions"])
        log_probabilities.extend(rollout["log_probabilities"])
        rewards.extend(returns)

        if rollout.get("legal_masks") is not None:
            legal_masks.extend(rollout["legal_masks"])

    # 3. Convert numerical fields to NumPy arrays
    actions = np.asarray(actions)
    log_probabilities = np.asarray(log_probabilities)
    rewards = np.asarray(rewards, dtype=np.float64)

    # 4. Subtract global mean return as baseline
    if bias_correction and len(rewards) > 0:
        rewards -= rewards.mean()

    # 5. Preserve None when no legal masks are provided
    if len(legal_masks) == 0:
        legal_masks = None
    else:
        legal_masks = np.asarray(legal_masks)

    return {
        "observations": observations,
        "actions": actions,
        "log_probabilities": log_probabilities,
        "legal_masks": legal_masks,
        "rewards": rewards
    }



def proximal_loss(
        log_probabilities,
        behaviour_log_probabilities,
        advantages,
        clip=0.2):
    """Compute the clipped policy loss and fraction of clipped ratios.

    Processing steps
    ----------------
    1. Compute the probability ratio for each sampled action:
       ``ratio = exp(log_probabilities - behaviour_log_probabilities)``.
    2. Clamp a copy: ``clipped = clamp(ratio, 1 - clip, 1 + clip)``.
    3. Compute ``loss = -mean(min(ratio * A, clipped * A))``.
    4. Compute ``deviation = mean(ratio != clipped)`` as a float.

    Gradient rules
    --------------
    - Treat old log probabilities and advantages as fixed data.
    - Let gradients flow only through current ``log_probabilities``.
    - For ``A > 0``, clipping stops rewarding ratios above ``1 + clip``.
    - For ``A < 0``, clipping stops rewarding ratios below ``1 - clip``.

    Parameters
    ----------
    log_probabilities : torch.Tensor
        Current log probability of each sampled action, shape ``(N,)``.
    behaviour_log_probabilities : torch.Tensor
        Log probability recorded when each action was sampled, shape ``(N,)``.
    advantages : torch.Tensor
        Fixed advantage for each action, shape ``(N,)``.
    clip : float
        Maximum useful relative change of an action probability.

    Returns
    -------
    tuple
        - ``loss``: scalar tensor for gradient descent.
        - ``deviation``: fraction of probability ratios outside the clipping interval,
          from 0 to 1.

    Examples
    --------
    >>> loss, deviation = proximal_loss(torch.zeros(2), torch.zeros(2),
    ...                                 torch.tensor([1.0, -1.0]))
    >>> float(loss), deviation
    (0.0, 0.0)
    >>> proximal_loss(torch.log(torch.tensor([1.5, 1.0])),
    ...               torch.zeros(2), torch.ones(2))[1]
    0.5
    """
    # Old policy probabilities and advantages are treated as fixed data
    behaviour_log_probabilities = behaviour_log_probabilities.detach()
    advantages = advantages.detach()

    # 1. Probability ratio:
    #    r_t = pi_current(a_t | s_t) / pi_old(a_t | s_t)
    ratio = torch.exp(
        log_probabilities - behaviour_log_probabilities
    )

    # 2. Clipped ratio
    clipped_ratio = torch.clamp(
        ratio,
        1.0 - clip,
        1.0 + clip
    )

    # 3. PPO clipped surrogate objective
    objective = torch.minimum(
        ratio * advantages,
        clipped_ratio * advantages
    )

    loss = -objective.mean()

    # 4. Fraction of ratios outside clipping interval
    deviation = (ratio != clipped_ratio).float().mean().item()

    return loss, deviation


class _PolicyBatchModel(nn.Module):
    """Adapt a policy to the MiDL batch protocol."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, batch):
        observations, actions, old_log_probs, advantages, masks = batch['data']
        logits = utils.mask_logits(self.policy(observations), masks)
        current = torch.log_softmax(logits, dim=-1).gather(
            1, actions[:, None])[:, 0]
        batch['signals'] = {'log_probability': current}
        return batch


def _clipped_ratio_metric(batch, clip):
    """Count clipped action ratios for the completed epoch's rollout batch."""
    _, _, old_log_probs, _, _ = batch['data']
    current = batch['signals']['log_probability']
    ratio = torch.exp(current - old_log_probs)
    clipped = ratio != ratio.clamp(1 - clip, 1 + clip)
    return clipped.sum(), clipped.numel()


def _rollout_loaders(task, dataset, batch_size, seed):
    """Convert processed rollouts to shuffled training and validation loaders."""
    actions = torch.as_tensor(dataset['actions'], dtype=torch.long)
    if not len(actions):
        return None, None
    old_log_probs = torch.as_tensor(
        dataset['log_probabilities'], dtype=torch.float32)
    advantages = torch.as_tensor(dataset['rewards'], dtype=torch.float32)
    collate_fn = None
    if dataset['legal_masks'] is None:
        # Encode long Crafter rollouts one minibatch at a time.
        training_data = range(len(actions))

        def collate_fn(indices):
            observations = task.encode(
                [dataset['observations'][index] for index in indices])
            masks = torch.ones((len(indices), task.num_actions), dtype=torch.bool)
            return (observations, actions[indices], old_log_probs[indices],
                    advantages[indices], masks)
    else:
        observations = task.encode(dataset['observations'])
        masks = torch.as_tensor(dataset['legal_masks'], dtype=torch.bool)
        training_data = torch.utils.data.TensorDataset(
            observations, actions, old_log_probs, advantages, masks)
    loader = torch.utils.data.DataLoader(
        training_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=collate_fn)
    validation_loader = torch.utils.data.DataLoader(
        training_data, batch_size=batch_size, collate_fn=collate_fn)
    return loader, validation_loader


def train_proximal_policy_gradient(
    policy, task, iterations, rollouts_per_iteration, gamma, learning_rate,
    clip=0.2, epochs_per_batch=10, batch_size=128, seed=0, device=None,
    show_progress=True, opponents=(), rollout_workers=1,
    training_batch_callback=None, rollout_batch_callback=None,
):
    """Train a policy for a fixed number of epochs on each fresh rollout batch.

    Student steps
    -------------
    - **Sample:** call ``tasks.sample_rollouts`` with the current policy,
      selected opponents, and ``reporter.record_rollout``.
    - **Process:** call ``process_rollouts`` and ``_rollout_loaders``. Each
      loader row contains observations, actions, old log probabilities,
      centered rewards, and legal-action masks.
    - **Build:** create an AdamW optimizer and a named loss that calls
      ``proximal_loss`` on the model's current log probabilities.
    - **Train:** call ``train_loop.train_model`` once for
      ``epochs_per_batch`` epochs, passing the same loader for validation.
    - **Supplied code:** the reporter records rewards, loss, clipped share,
      steps, and plots. There is no early stopping.

    Parameters
    ----------
    policy : torch.nn.Module
        Policy updated in place.
    task : object
        Supplies ``encode`` for the rollout observations.
    iterations, rollouts_per_iteration : int
        Fresh rollout batches and games in each batch.
    gamma, learning_rate, clip : float
        Discount, AdamW learning rate, and PPO ratio clipping width.
    epochs_per_batch, batch_size, seed : int
        Training epochs for every batch, minibatch size, and random seed.
    device : torch.device or str, optional
        Training device. The policy returns to its original device.
    show_progress : bool
        Show the live rollout bar outside grading.
    opponents : sequence
        Go opponents sampled equally, one per whole game.
    rollout_workers : int
        Concurrent Go games per batch.
    training_batch_callback : callable, optional
        Called after all epochs as ``callback(policy, batch_number, epochs)``.
    rollout_batch_callback : callable, optional
        Called after sampling as ``callback(rollouts, batch_number)``.

    Returns
    -------
    dict
        Per-batch return, clipped share, epoch count, loss, and gradient steps.
    """
    if epochs_per_batch < 1:
        raise ValueError('epochs_per_batch must be positive')

    opponents = tuple(opponents)

    if isinstance(task, tasks.SelfPlayGoTask) and not opponents:
        raise ValueError('SelfPlayGoTask requires explicitly listed opponents')

    generator = torch.Generator().manual_seed(seed)
    original_device = next(policy.parameters()).device
    training_device = original_device if device is None else torch.device(device)

    reporter = callbacks.ProximalTrainingReporter(
        task, iterations, rollouts_per_iteration, epochs_per_batch, opponents,
        show_progress, rollout_callback=rollout_batch_callback,
        training_callback=training_batch_callback)

    model = _PolicyBatchModel(policy)

    for iteration in range(iterations):
        reporter.start_batch(iteration + 1, iterations)
        policy.cpu()

        # Sampling
        rollouts = tasks.sample_rollouts(
            task=task,
            policy=policy,
            iteration=iteration,
            episodes_per_iteration=rollouts_per_iteration,
            generator=generator,
            opponents=opponents,
            max_workers=rollout_workers,
            rollout_callbacks=(reporter.record_rollout,),
        )

        reporter.after_rollouts(rollouts, iteration + 1)

        # Data processing
        dataset = process_rollouts(
            rollouts,
            gamma=gamma,
            bias_correction=True
        )

        # Discount + center rewards, then make minibatches of actions.

        loader, validation_loader = _rollout_loaders(
            task, dataset, batch_size, seed + iteration)

        optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=learning_rate
        )

        # Build one optimizer and the named PPO loss for this rollout batch.

        def ppo_loss(batch):
            _, _, old_log_probs, advantages, _ = batch['data']

            current_log_probs = batch['signals']['log_probability']

            value, _ = proximal_loss(
                current_log_probs,
                old_log_probs,
                advantages,
                clip=clip
            )

            return value

        loss = {'proximal': ppo_loss}

        # Training
        fit = None

        if loader is not None and optimizer is not None and loss is not None:
            model.to(training_device)

            fit = train_loop.train_model(
                model=model,
                n_epochs=epochs_per_batch,
                train_dl=loader,
                valid_dl=validation_loader,
                loss=loss,
                optimizer=optimizer,
                metrics={
                    "clipped_share": lambda batch: _clipped_ratio_metric(batch, clip)
                },
                device=training_device,
                show_progress=show_progress,
            )

        # Fit for all epochs; clipped share is a metric, not a stop rule.
        # Evaluation callbacks encode Crafter observations on the CPU.
        policy.cpu()
        reporter.finish_batch(policy, rollouts, fit, loader,
                              iteration + 1, iterations)

    policy.to(original_device)
    reporter.close()
    return reporter.history