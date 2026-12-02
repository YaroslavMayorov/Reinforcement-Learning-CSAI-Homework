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

    ## YOUR CODE HERE
    # -- start --
    for rollout in rollouts:
        new_observations = rollout["observations"]
        new_actions = rollout["actions"]
        new_log_probabilities = rollout["log_probabilities"]
        new_legal_masks = rollout["legal_masks"]
        new_rewards = np.array(rollout["rewards"], dtype=float, copy=True)

        for index in reversed(range(len(new_rewards))):
            if index < len(new_observations) - 1:
                new_rewards[index] = new_rewards[index + 1] * gamma + new_rewards[index]

        observations.extend(new_observations)
        actions.extend(new_actions)
        log_probabilities.extend(new_log_probabilities)
        if new_legal_masks is not None:
            legal_masks.extend(new_legal_masks)
        rewards.extend(new_rewards)

    actions = np.array(actions)
    log_probabilities = np.array(log_probabilities)
    legal_masks = np.array(legal_masks) if legal_masks else None
    rewards = np.array(rewards)
    if bias_correction:
        rewards -= rewards.mean()
    # -- end --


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
    loss, deviation = log_probabilities.sum() * 0, 0.0
    ## YOUR CODE HERE
    # -- start --
    ratio = torch.exp(log_probabilities - behaviour_log_probabilities.detach())
    advantage = advantages.detach()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    deviation = float((ratio != clipped).float().mean())
    # -- end --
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
        rollouts = []
        ## YOUR CODE HERE
        # Sample new games with the current policy and listed opponents.
        # -- start --
        rollouts = tasks.sample_rollouts(
            task, policy, iteration, rollouts_per_iteration, generator,
            rollout_callbacks=(reporter.record_rollout,), opponents=opponents,
            max_workers=rollout_workers)
        # -- end --
        reporter.after_rollouts(rollouts, iteration + 1)

        dataset = None
        loader = validation_loader = None
        ## YOUR CODE HERE
        # Discount and center rewards, then make minibatches of learner actions.
        # -- start --
        dataset = process_rollouts(rollouts, gamma=gamma)
        # -- end --

        if dataset is not None:
            loader, validation_loader = _rollout_loaders(
                task, dataset, batch_size, seed + iteration)

        optimizer = loss = None
        ## YOUR CODE HERE
        # Build one optimizer and the named PPO loss for this rollout batch.
        # -- start --
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.01)

        def proximal_batch_loss(batch):
            _, _, old_log_probs, advantages, _ = batch['data']
            current = batch['signals']['log_probability']
            return proximal_loss(current, old_log_probs, advantages, clip)[0]

        loss = {'proximal': proximal_batch_loss}
        # -- end --

        fit = None
        if loader is not None and optimizer is not None and loss is not None:
            pass  # Runnable stub when the student block is removed.
            ## YOUR CODE HERE
            # Fit for all epochs; clipped share is a metric, not a stop rule.
            # -- start --
            fit = train_loop.train_model(
                model, epochs_per_batch, loader, validation_loader,
                loss, optimizer,
                metrics={'clipped_share': lambda batch: _clipped_ratio_metric(
                    batch, clip)},
                device=training_device, show_progress=False)
            # -- end --
        reporter.finish_batch(policy, rollouts, fit, loader,
                              iteration + 1, iterations)

    policy.to(original_device)
    reporter.close()
    return reporter.history


# """REINFORCE with a baseline: learn to act from the rewards of the agent's own episodes."""
#
# import numpy as np
# import torch
# from torch import nn
#
# from . import tasks, utils
#
#
# def discounted_returns(rewards, gamma):
#     """Discounted return from every step of one episode.
#
#     The return of step ``t`` is ``rewards[t] + gamma * rewards[t + 1] +
#     gamma ** 2 * rewards[t + 2] + ...``, up to the end of the episode.
#
#     Parameters
#     ----------
#     rewards : sequence of float
#         Rewards of one episode, one per step.
#     gamma : float
#         Discount factor, between 0 and 1.
#
#     Returns
#     -------
#     numpy.ndarray
#         ``float64`` array with the same length as ``rewards``.
#
#     Examples
#     --------
#     >>> discounted_returns([1.0, 0.0, 2.0], gamma=0.5)
#     array([1.5, 1. , 2. ])
#     """
#     returns = np.zeros(len(rewards), dtype=np.float64)
#     ## YOUR CODE HERE
#     # Go through the episode backwards: return[t] = reward[t] + gamma * return[t + 1]
#     # -- start --
#     running = 0.0
#     for step in reversed(range(len(rewards))):
#         running = rewards[step] + gamma * running
#         returns[step] = running
#     # -- end --
#     return returns
#
#
# def policy_gradient_loss(logits, actions, advantages):
#     """The policy gradient loss of a batch of steps.
#
#     The loss is minus the mean of ``log pi(action | observation) *
#     advantage``: actions that went better than expected (a positive
#     advantage) become more likely, actions that went worse become less
#     likely.
#
#     Parameters
#     ----------
#     logits : torch.Tensor
#         Shape ``(N, num_actions)``, illegal actions already masked.
#     actions : torch.Tensor
#         Actions that were taken, integers of shape ``(N,)``.
#     advantages : torch.Tensor
#         Advantages of these steps, shape ``(N,)``. They are constants: no
#         gradient flows into them.
#
#     Returns
#     -------
#     torch.Tensor
#         Scalar loss.
#
#     Examples
#     --------
#     >>> logits = torch.zeros(2, 3)  # pi = 1/3 for every action
#     >>> policy_gradient_loss(logits, torch.tensor([0, 1]), torch.tensor([1.0, 1.0]))
#     tensor(1.0986)
#     """
#     loss = torch.zeros(())
#     ## YOUR CODE HERE
#     # log pi of the taken actions: torch.log_softmax, then gather
#     # -- start --
#     log_probabilities = torch.log_softmax(logits, dim=-1)
#     taken = log_probabilities.gather(1, actions.long()[:, None])[:, 0]
#     loss = -(taken * advantages.detach()).mean()
#     # -- end --
#     return loss
#
#
# def value_loss(values, returns):
#     """Mean squared error between the predicted values and the returns.
#
#     Parameters
#     ----------
#     values : torch.Tensor
#         Values predicted by the value network, shape ``(N,)``.
#     returns : torch.Tensor
#         Targets of the same steps, shape ``(N,)``. No gradient flows into
#         them.
#
#     Returns
#     -------
#     torch.Tensor
#         Scalar loss.
#
#     Examples
#     --------
#     >>> value_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.0]))
#     tensor(2.5000)
#     """
#     loss = torch.zeros(())
#     ## YOUR CODE HERE
#     # -- start --
#     loss = ((values - returns.detach()) ** 2).mean()
#     # -- end --
#     return loss
#
#
# def policy_gradient_step(
#     policy,
#     value_network,
#     optimizer,
#     inputs,
#     actions,
#     returns,
#     legal_masks=None,
#     clip_norm=1.0,
# ):
#     """Make one gradient step of both networks on a batch of steps.
#
#     Both networks stay in evaluation mode (given). Unlike in behavior
#     cloning, the data comes from the policy itself: the games were played in
#     evaluation mode, where batch normalization uses its running statistics,
#     and the gradient must be the one of that same policy. In training mode
#     batch normalization would use the statistics of the batch instead, a
#     different policy; then the steps can push the policy anywhere (in
#     Crafter it learns to always walk down).
#
#     Your part:
#
#         1. ``values``: the value network on the ``inputs``, shape ``(N,)``;
#            the logits of the policy, with the illegal actions masked
#            (``rl.utils.mask_logits``)
#         2. ``advantages = returns - values``, a constant (``values.detach()``)
#         3. loss: the policy gradient loss with the advantages plus the value
#            loss of the values and the returns
#         4. clear the gradients, backpropagate, limit the norm of the gradient
#            of the parameters of both networks together to ``clip_norm``
#            (``torch.nn.utils.clip_grad_norm_``), make a step of the optimizer
#
#     Parameters
#     ----------
#     policy : torch.nn.Module
#         Maps ``inputs`` to logits of shape ``(N, num_actions)``.
#     value_network : torch.nn.Module
#         Maps ``inputs`` to values of shape ``(N, 1)``.
#     optimizer : torch.optim.Optimizer
#         Optimizer of the parameters of both networks.
#     inputs : torch.Tensor
#         Encoded observations, first dimension ``N``.
#     actions : numpy.ndarray or torch.Tensor
#         Actions that were taken, integers of shape ``(N,)``.
#     returns : numpy.ndarray or torch.Tensor
#         Returns of these steps, shape ``(N,)``.
#     legal_masks : numpy.ndarray, optional
#         Boolean, shape ``(N, num_actions)``; ``None`` if every action is legal.
#     clip_norm : float
#         Maximal norm of the gradient.
#
#     Returns
#     -------
#     float
#         The total loss of the batch (before the step).
#     """
#     actions = torch.as_tensor(actions).long()
#     returns = torch.as_tensor(returns).float()
#     policy.eval()
#     value_network.eval()
#     loss = torch.zeros(())
#     ## YOUR CODE HERE
#     # -- start --
#     values = value_network(inputs)[:, 0]
#     logits = utils.mask_logits(policy(inputs), legal_masks)
#     advantages = returns - values.detach()
#     loss = policy_gradient_loss(logits, actions, advantages) + value_loss(values, returns)
#     optimizer.zero_grad()
#     loss.backward()
#     nn.utils.clip_grad_norm_(
#         list(policy.parameters()) + list(value_network.parameters()), max_norm=clip_norm)
#     optimizer.step()
#     # -- end --
#     return float(loss.item())
#
#
# def train_policy_gradient(
#     policy,
#     value_network,
#     task,
#     iterations,
#     episodes_per_iteration,
#     gamma,
#     learning_rate,
#     seed,
#     weight_decay=0.01,
#     clip_norm=1.0,
#     iteration_callbacks=(),
#     episode_callbacks=(),
# ):
#     """Train ``policy`` and ``value_network`` in place with REINFORCE and a
#     learned baseline.
#
#     Given: the optimizer (AdamW for the parameters of both networks), the
#     random generator of the actions, the episodes of every iteration
#     (rl.tasks.sample_episodes: new worlds in every iteration) and their
#     steps as one batch. Your part, for every iteration:
#
#         1. the discounted returns of every episode, put together in one array
#            in the order of the episodes
#         2. normalize them: subtract their mean, divide by their standard
#            deviation plus 1e-8
#         3. one policy_gradient_step on all the steps of the iteration
#
#     Parameters
#     ----------
#     policy : torch.nn.Module
#         Maps encoded observations to logits.
#     value_network : torch.nn.Module
#         Maps encoded observations to values of shape ``(N, 1)``.
#     task : object
#         An environment of ``rl.tasks``, such as ``GoTask``.
#     iterations : int
#         Number of gradient steps.
#     episodes_per_iteration : int
#         Episodes played before every step.
#     gamma : float
#         Discount factor.
#     learning_rate : float
#         AdamW learning rate.
#     seed : int
#         Seed of the random choices of the actions.
#     weight_decay : float
#         AdamW weight decay.
#     clip_norm : float
#         Maximal norm of the gradient.
#     iteration_callbacks : sequence of callable
#         Called in order as ``callback(num_iterations, mean_return, loss)``
#         after every iteration: the iterations done (1, 2, ...), the mean
#         total reward of its episodes and the loss of its step.
#     episode_callbacks : sequence of callable
#         Called in order as ``callback(num_episodes, episode_return)`` after
#         every episode, with the episodes played so far and the total reward of
#         the episode.
#
#     Returns
#     -------
#     list of float
#         Mean total reward of the episodes of every iteration.
#     """
#     generator = torch.Generator().manual_seed(seed)
#     optimizer = torch.optim.AdamW(
#         list(policy.parameters()) + list(value_network.parameters()),
#         lr=learning_rate,
#         weight_decay=weight_decay,
#     )
#     history = []
#     for iteration in range(iterations):
#         episodes = tasks.sample_episodes(
#             task, policy, iteration, episodes_per_iteration, generator, episode_callbacks)
#         inputs, actions, legal_masks = tasks.stack_episodes(task, episodes)
#         loss = 0.0
#         ## YOUR CODE HERE
#         # -- start --
#         returns = np.concatenate(
#             [discounted_returns(episode["rewards"], gamma) for episode in episodes])
#         returns = (returns - returns.mean()) / (returns.std() + 1e-8)
#         loss = policy_gradient_step(
#             policy, value_network, optimizer, inputs, actions, returns,
#             legal_masks=legal_masks, clip_norm=clip_norm)
#         # -- end --
#         history.append(tasks.mean_return(episodes))
#         for callback in iteration_callbacks:
#             callback(iteration + 1, history[-1], loss)
#     return history
#
#
# # ---------------------------------------------------------------------------
# # Off-policy policy gradient: every batch of episodes is reused for several
# # gradient steps, so the policy that learns (pi) moves away from the policy
# # that played (mu, the "behaviour" policy) and the gradient needs the
# # importance ratios pi(a_t | s_t) / mu(a_t | s_t).
# # ---------------------------------------------------------------------------
#
# ADVANTAGE_KINDS = ("episode", "reward_to_go", "baseline")
# VARIANTS = {
#     # name: (kind of advantage, proximal update)
#     "collapse": ("baseline", False),
#     "is": ("episode", True),
#     "causal": ("reward_to_go", True),
#     "baseline": ("baseline", True),
# }
#
#
# def taken_log_probabilities(logits, actions):
#     """``log pi(a_t | s_t)`` of the actions that were taken.
#
#     Parameters
#     ----------
#     logits : torch.Tensor
#         Shape ``(N, num_actions)``, illegal actions already masked.
#     actions : torch.Tensor
#         Integers of shape ``(N,)``.
#
#     Returns
#     -------
#     torch.Tensor
#         Shape ``(N,)``; the gradient flows into ``logits``.
#
#     Examples
#     --------
#     >>> taken_log_probabilities(torch.zeros(2, 4), torch.tensor([0, 3]))
#     tensor([-1.3863, -1.3863])
#     """
#     result = torch.zeros(len(actions))
#     ## YOUR CODE HERE
#     # log_softmax over the actions, then the entry of the taken action (gather)
#     # -- start --
#     result = torch.log_softmax(logits, dim=-1).gather(1, actions.long()[:, None])[:, 0]
#     # -- end --
#     return result
#
#
# def advantages(returns, values, lengths, kind):
#     """How much better than expected every step was, in one of three ways.
#
#     The steps of several episodes come one after another; ``lengths`` gives
#     the number of steps of every episode, in order.
#
#     - ``"episode"``: the return of the whole episode, ``G_0``, for every
#       step of it (every action gets the credit of the whole game);
#     - ``"reward_to_go"``: ``G_t``, the return from the step on (causality:
#       an action cannot change the rewards that came before it);
#     - ``"baseline"``: ``G_t - V(s_t)`` (the value network's prediction is
#       subtracted, so that the advantage is not biased by the general level
#       of the returns).
#
#     Parameters
#     ----------
#     returns : torch.Tensor
#         ``G_t`` of every step, shape ``(N,)``.
#     values : torch.Tensor
#         ``V(s_t)`` of every step, shape ``(N,)``; used only by ``"baseline"``.
#     lengths : sequence of int
#         Steps of every episode; they sum to ``N``.
#     kind : str
#         One of ``ADVANTAGE_KINDS``.
#
#     Returns
#     -------
#     torch.Tensor
#         Shape ``(N,)``, a constant (no gradient flows out of it).
#
#     Examples
#     --------
#     >>> returns = torch.tensor([3.0, 2.0, 1.0, 5.0])
#     >>> advantages(returns, torch.zeros(4), [3, 1], "episode")
#     tensor([3., 3., 3., 5.])
#     """
#     if kind not in ADVANTAGE_KINDS:
#         raise ValueError(f"kind must be one of {ADVANTAGE_KINDS}, got {kind!r}")
#     result = torch.zeros_like(returns)
#     ## YOUR CODE HERE
#     # -- start --
#     if kind == "episode":
#         starts = torch.as_tensor(np.cumsum([0] + list(lengths)[:-1]), device=returns.device)
#         result = torch.repeat_interleave(returns[starts], torch.as_tensor(list(lengths), device=returns.device))
#     elif kind == "reward_to_go":
#         result = returns.clone()
#     else:
#         result = returns - values
#     # -- end --
#     return result.detach()
#
#
# def proximal_loss(log_probabilities, behaviour_log_probabilities, advantages, clip=0.2):
#     """The clipped (proximal) policy gradient loss and the mean deviation.
#
#     ``r_t = pi(a_t | s_t) / mu(a_t | s_t) = exp(log pi - log mu)`` is the
#     importance ratio of every step. The loss is minus the mean of
#
#         min(r_t * A_t, clip(r_t, 1 - clip, 1 + clip) * A_t),
#
#     so a step whose ratio has moved more than ``clip`` away from 1 in the
#     direction that the advantage asks for gives no more gradient.
#
#     Parameters
#     ----------
#     log_probabilities : torch.Tensor
#         ``log pi`` of the taken actions, shape ``(N,)``, with gradient.
#     behaviour_log_probabilities : torch.Tensor
#         ``log mu`` of the same actions, recorded when they were played.
#     advantages : torch.Tensor
#         ``A_t``, shape ``(N,)``, constants.
#     clip : float
#         Largest relative change of a ratio that still gives gradient.
#
#     Returns
#     -------
#     tuple
#         ``(loss, deviation)``: the scalar loss and ``mean |r_t - 1|`` as a
#         float, the average relative change of the probabilities.
#
#     Examples
#     --------
#     >>> loss, deviation = proximal_loss(torch.zeros(2), torch.zeros(2), torch.tensor([1.0, -1.0]))
#     >>> float(loss), deviation
#     (0.0, 0.0)
#     """
#     loss, deviation = log_probabilities.sum() * 0, 0.0
#     ## YOUR CODE HERE
#     # -- start --
#     ratios = torch.exp(log_probabilities - behaviour_log_probabilities.detach())
#     clipped = ratios.clamp(1 - clip, 1 + clip)
#     loss = -torch.minimum(ratios * advantages, clipped * advantages).mean()
#     deviation = float((ratios.detach() - 1).abs().mean())
#     # -- end --
#     return loss, deviation
#
#
# def importance_weights(log_probabilities, behaviour_log_probabilities, lengths):
#     """Cumulative importance weights ``rho_{0:t}`` of every step (given).
#
#     ``rho_{0:t} = prod_{k <= t} r_k = exp(sum_{k <= t} log r_k)``: the ratio
#     of the probabilities of the episode so far under the new and the old
#     policy. In logs the product is a sum, computed per episode (``lengths``
#     holds the steps of every episode). The weights are constants (detached).
#     """
#     log_ratios = (log_probabilities - behaviour_log_probabilities).detach()
#     cumulative = torch.cat([torch.cumsum(part, dim=0) for part in torch.split(log_ratios, list(lengths))])
#     return torch.exp(cumulative)
#
#
# def importance_sampling_loss(log_probabilities, weights, advantages):
#     """The plain off-policy loss with cumulative importance weights (given).
#
#     Every step is weighted by ``rho_{0:t}`` of ``importance_weights``, with
#     no limit: the demonstration of what goes wrong without a proximity
#     constraint. The weights are numbers, so the loss works on any
#     mini-batch of steps.
#     """
#     return -(weights * advantages * log_probabilities).mean()
#
#
# def _taken_log_probabilities_in_batches(policy, inputs, actions, legal_masks, batch_size):
#     """``log pi`` of the taken actions of all steps, ``batch_size`` at a time, without gradients."""
#     parts = []
#     with torch.no_grad():
#         for start in range(0, len(actions), batch_size):
#             masks = None if legal_masks is None else legal_masks[start:start + batch_size]
#             logits = utils.mask_logits(policy(inputs[start:start + batch_size]), masks)
#             parts.append(taken_log_probabilities(logits, actions[start:start + batch_size]))
#     return torch.cat(parts)
#
#
# def _values_in_batches(value_network, inputs, batch_size):
#     """``V(s_t)`` of all steps, ``batch_size`` at a time, without gradients."""
#     with torch.no_grad():
#         return torch.cat([value_network(inputs[start:start + batch_size])[:, 0]
#                           for start in range(0, len(inputs), batch_size)])
#
#
# def train_off_policy(
#     policy,
#     value_network,
#     task,
#     variant,
#     iterations,
#     episodes_per_iteration,
#     gamma,
#     learning_rate,
#     seed,
#     resample_threshold=0.2,
#     clip=0.2,
#     max_reuse=3000,
#     batch_size=128,
#     weight_decay=0.01,
#     clip_norm=1.0,
#     device=None,
#     iteration_callbacks=(),
#     episode_callbacks=(),
#     return_scale=1.0,
#     critic="monte_carlo",
#     step_callbacks=(),
# ):
#     """Train ``policy`` and ``value_network`` in place, reusing every batch.
#
#     Given, for every iteration: the episodes (``tasks.sample_episodes``,
#     played on the CPU), their discounted returns, the log-probabilities
#     ``log mu`` of the played actions (recorded while playing, by the policy
#     that played them), and everything moved to ``device``. The steps of the episodes are then a dataset, as in PPO.
#     Your part, the epochs over this dataset:
#
#         1. the values ``V(s_t)`` of all steps (``_values_in_batches``) and
#            the advantages of the variant's kind (``VARIANTS[variant][0]``),
#            once per batch of episodes: they stay fixed for all its epochs
#         2. at the start of every epoch, ``log pi`` of all taken actions
#            (``_taken_log_probabilities_in_batches``, no gradients) and the
#            share of them whose ratio ``r_t = exp(log pi - log mu)`` is more
#            than ``clip`` away from 1; when it reaches
#            ``resample_threshold``, stop: new episodes are played (the first
#            epoch always happens, all ratios are 1 there); for ``"collapse"``
#            also the weights ``importance_weights`` of this epoch
#         3. the epoch: the steps in a new random order (``torch.randperm``
#            with ``generator``), in mini-batches of ``batch_size`` steps; for
#            every mini-batch ``log pi`` of its taken actions (masked logits),
#            the policy loss (``proximal_loss`` for the proximal variants,
#            ``importance_sampling_loss`` with the mini-batch's weights for
#            ``"collapse"``) plus ``value_loss`` of its values and returns;
#            clear the gradients, backpropagate, clip the gradient norm of
#            both networks to ``clip_norm``, make a step, and call every
#            ``step_callbacks(epoch, num_steps, clipped_share)``
#
#     The same rule holds for every variant. After ``max_reuse`` epochs on one
#     batch, new episodes are played anyway: a policy that can no longer move
#     its ratios past the clip (for example, one that is already deterministic
#     on every taken action while all advantages are positive) would otherwise
#     train on the same episodes forever.
#
#     ``critic`` chooses what the value network learns and what the returns
#     of a step are: ``"monte_carlo"`` uses the discounted returns ``G_t``;
#     ``"bootstrap"`` (Actor-Critic) replaces them by the one-step targets
#     ``r_t + gamma * V(s_{t+1})`` of ``actor_critic.one_step_targets``,
#     computed once per batch with the value network of that moment. The
#     gradient steps (your part) are the same for both.
#
#     ``return_scale`` multiplies the returns before anything else: Crafter's
#     returns are in the hundreds, and scaled to about 1 they keep the value
#     targets and the advantages in the range that the learning rate and the
#     gradient clip expect. It changes no comparison between the variants.
#
#     Returns
#     -------
#     dict
#         Lists, one entry per iteration: ``"mean_return"`` (unscaled),
#         ``"loss"`` (of the last step), ``"gradient_steps"`` (mini-batch
#         steps), ``"epochs"`` and ``"clipped_share"`` (the share of actions
#         whose ratio had moved more than ``clip`` when the batch was dropped).
#     """
#     if variant not in VARIANTS:
#         raise ValueError(f"variant must be one of {tuple(VARIANTS)}, got {variant!r}")
#     if batch_size < 1:
#         raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
#     if max_reuse < 1:
#         raise ValueError(f"max_reuse must be at least 1, got {max_reuse!r}")
#     if not 0 < resample_threshold <= 1:
#         raise ValueError(f"resample_threshold must be in (0, 1], got {resample_threshold!r}")
#     if critic not in ("monte_carlo", "bootstrap"):
#         raise ValueError(f"critic must be 'monte_carlo' or 'bootstrap', got {critic!r}")
#     # actor_critic imports this module, so it is imported here, when it is needed.
#     from . import actor_critic
#     kind, proximal = VARIANTS[variant]
#     original_device = next(policy.parameters()).device
#     device = original_device if device is None else torch.device(device)
#     generator = torch.Generator().manual_seed(seed)
#     parameters = list(policy.parameters()) + list(value_network.parameters())
#     optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
#     history = {"mean_return": [], "loss": [], "gradient_steps": [], "epochs": [], "clipped_share": []}
#     for iteration in range(iterations):
#         policy.to(original_device)
#         value_network.to(original_device)
#         episodes = tasks.sample_episodes(
#             task, policy, iteration, episodes_per_iteration, generator, episode_callbacks)
#         inputs, actions, legal_masks = tasks.stack_episodes(task, episodes)
#         lengths = [len(episode["actions"]) for episode in episodes]
#         returns = torch.as_tensor(np.concatenate(
#             [discounted_returns(episode["rewards"], gamma) for episode in episodes])).float()
#         returns = returns * return_scale
#         actions = torch.as_tensor(actions).long()
#         if legal_masks is not None:
#             legal_masks = torch.as_tensor(legal_masks)
#         # log mu: the probabilities of the played actions, recorded while playing.
#         behaviour = torch.as_tensor(np.concatenate(
#             [episode["log_probabilities"] for episode in episodes])).float()
#         policy.to(device)
#         value_network.to(device)
#         inputs, actions, returns, behaviour = (
#             inputs.to(device), actions.to(device), returns.to(device), behaviour.to(device))
#         if legal_masks is not None:
#             legal_masks = legal_masks.to(device)
#         if critic == "bootstrap":
#             rewards = torch.as_tensor(np.concatenate(
#                 [episode["rewards"] for episode in episodes])).float().to(device) * return_scale
#             returns = actor_critic.one_step_targets(
#                 rewards, _values_in_batches(value_network, inputs, batch_size), lengths, gamma)
#
#         loss, steps, epochs, clipped_share = 0.0, 0, 0, 0.0
#         ## YOUR CODE HERE
#         # -- start --
#         rollout_advantages = advantages(
#             returns, _values_in_batches(value_network, inputs, batch_size), lengths, kind)
#         num_samples = len(actions)
#         while epochs < max_reuse:
#             current = _taken_log_probabilities_in_batches(policy, inputs, actions, legal_masks, batch_size)
#             clipped_share = float(((torch.exp(current - behaviour) - 1).abs() > clip).float().mean())
#             if clipped_share >= resample_threshold:
#                 break
#             if not proximal:
#                 weights = importance_weights(current, behaviour, lengths)
#             order = torch.randperm(num_samples, generator=generator).to(device)
#             for start in range(0, num_samples, batch_size):
#                 index = order[start:start + batch_size]
#                 masks = None if legal_masks is None else legal_masks[index]
#                 log_probabilities = taken_log_probabilities(
#                     utils.mask_logits(policy(inputs[index]), masks), actions[index])
#                 if proximal:
#                     policy_loss, _ = proximal_loss(
#                         log_probabilities, behaviour[index], rollout_advantages[index], clip)
#                 else:
#                     policy_loss = importance_sampling_loss(
#                         log_probabilities, weights[index], rollout_advantages[index])
#                 total = policy_loss + value_loss(value_network(inputs[index])[:, 0], returns[index])
#                 optimizer.zero_grad()
#                 total.backward()
#                 nn.utils.clip_grad_norm_(parameters, max_norm=clip_norm)
#                 optimizer.step()
#                 loss, steps = float(total.item()), steps + 1
#                 for callback in step_callbacks:
#                     callback(epochs + 1, steps, clipped_share)
#             epochs += 1
#         # -- end --
#         history["mean_return"].append(tasks.mean_return(episodes))
#         history["loss"].append(loss)
#         history["gradient_steps"].append(steps)
#         history["epochs"].append(epochs)
#         history["clipped_share"].append(clipped_share)
#         for callback in iteration_callbacks:
#             callback(iteration + 1, history["mean_return"][-1], loss)
#     policy.to(original_device)
#     value_network.to(original_device)
#     return history
