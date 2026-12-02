"""Advantage actor-critic (A2C): the critic's values make the advantages.

REINFORCE judges an action by the whole return of the episode after it,
which is very noisy: it also counts the luck of every later step. The
actor-critic judges it by the next rewards and the value of where it led,
as predicted by the critic (the value network). Generalized advantage
estimation (GAE) mixes the two: ``lam = 1`` is the REINFORCE advantage,
``lam = 0`` the one-step advantage.
"""

import numpy as np
import torch
from torch import nn

from . import policy_gradient, tasks, utils


def gae_advantages(rewards, values, gamma, lam):
    """Generalized advantage estimates of every step of one finished episode.

    The one-step error of step ``t`` is ``delta[t] = rewards[t] + gamma *
    values[t + 1] - values[t]``, where the value after the last step is 0
    (the episode is over). The advantage is ``delta[t] + gamma * lam *
    delta[t + 1] + (gamma * lam) ** 2 * delta[t + 2] + ...``.

    Parameters
    ----------
    rewards : sequence of float
        Rewards of the episode, one per step.
    values : sequence of float
        Values the critic predicts for the observation of every step, the
        same length as ``rewards``.
    gamma : float
        Discount factor.
    lam : float
        GAE parameter, between 0 and 1.

    Returns
    -------
    numpy.ndarray
        ``float64`` array with the same length as ``rewards``.

    Examples
    --------
    >>> gae_advantages([1.0, 1.0], values=[0.5, 0.5], gamma=1.0, lam=1.0)
    array([1.5, 0.5])
    >>> gae_advantages([1.0, 1.0], values=[0.5, 0.5], gamma=1.0, lam=0.0)
    array([1. , 0.5])
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    advantages = np.zeros(len(rewards), dtype=np.float64)
    ## YOUR CODE HERE
    # Go through the episode backwards: advantage[t] = delta[t] + gamma * lam * advantage[t + 1]
    # -- start --
    next_values = np.append(values[1:], 0.0)
    deltas = rewards + gamma * next_values - values
    running = 0.0
    for step in reversed(range(len(rewards))):
        running = deltas[step] + gamma * lam * running
        advantages[step] = running
    # -- end --
    return advantages


def policy_entropy(logits):
    """Mean entropy of the action distributions ``softmax(logits)``.

    The entropy ``-sum(p * log p)`` is large when the policy is unsure and 0
    when it always takes the same action. A bonus for it keeps the policy
    from becoming sure too early, before it has tried the other actions.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(N, num_actions)``, illegal actions masked with
        ``rl.utils.mask_logits`` (they have the probability 0 and add
        nothing).

    Returns
    -------
    torch.Tensor
        Scalar, the mean over the ``N`` rows.

    Examples
    --------
    >>> policy_entropy(torch.zeros(1, 4))  # uniform over 4 actions: log 4
    tensor(1.3863)
    """
    entropy = torch.zeros(())
    ## YOUR CODE HERE
    # Use torch.softmax and torch.log_softmax
    # -- start --
    probabilities = torch.softmax(logits, dim=-1)
    log_probabilities = torch.log_softmax(logits, dim=-1)
    entropy = -(probabilities * log_probabilities).sum(dim=-1).mean()
    # -- end --
    return entropy


def actor_critic_step(
    policy,
    value_network,
    optimizer,
    inputs,
    actions,
    advantages,
    targets,
    legal_masks=None,
    value_weight=0.5,
    entropy_weight=0.01,
    clip_norm=1.0,
):
    """Make one gradient step of the actor (policy) and the critic (values).

    Both networks stay in evaluation mode (given), for the reason explained
    in ``rl.policy_gradient.policy_gradient_step``. Your part:

        1. the values of the critic for the ``inputs``, shape ``(N,)``, and
           the logits of the policy with the illegal actions masked
           (``rl.utils.mask_logits``)
        2. loss = policy gradient loss with the ``advantages``
           + ``value_weight`` * value loss of the values and the ``targets``
           - ``entropy_weight`` * entropy of the policy
        3. clear the gradients, backpropagate, limit the norm of the gradient
           of the parameters of both networks together to ``clip_norm``, make
           a step of the optimizer

    Parameters
    ----------
    policy : torch.nn.Module
        Maps ``inputs`` to logits of shape ``(N, num_actions)``.
    value_network : torch.nn.Module
        Maps ``inputs`` to values of shape ``(N, 1)``.
    optimizer : torch.optim.Optimizer
        Optimizer of the parameters of both networks.
    inputs : torch.Tensor
        Encoded observations, first dimension ``N``.
    actions : numpy.ndarray or torch.Tensor
        Actions that were taken, integers of shape ``(N,)``.
    advantages : numpy.ndarray or torch.Tensor
        Advantages of these steps, shape ``(N,)``.
    targets : numpy.ndarray or torch.Tensor
        What the critic should predict for these steps, shape ``(N,)``.
    legal_masks : numpy.ndarray, optional
        Boolean, shape ``(N, num_actions)``; ``None`` if every action is legal.
    value_weight : float
        Weight of the value loss.
    entropy_weight : float
        Weight of the entropy bonus.
    clip_norm : float
        Maximal norm of the gradient.

    Returns
    -------
    float
        The total loss of the batch (before the step).
    """
    actions = torch.as_tensor(actions).long()
    advantages = torch.as_tensor(advantages).float()
    targets = torch.as_tensor(targets).float()
    policy.eval()
    value_network.eval()
    loss = torch.zeros(())
    ## YOUR CODE HERE
    # -- start --
    values = value_network(inputs)[:, 0]
    logits = utils.mask_logits(policy(inputs), legal_masks)
    loss = (policy_gradient.policy_gradient_loss(logits, actions, advantages)
            + value_weight * policy_gradient.value_loss(values, targets)
            - entropy_weight * policy_entropy(logits))
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(
        list(policy.parameters()) + list(value_network.parameters()), max_norm=clip_norm)
    optimizer.step()
    # -- end --
    return float(loss.item())


def predict_values(value_network, inputs, batch_size=2048):
    """Values of the critic for a batch of inputs, without gradients.

    Returns
    -------
    numpy.ndarray
        ``float64`` array of shape ``(N,)``.
    """
    value_network.eval()
    with torch.no_grad():
        values = [value_network(inputs[start:start + batch_size])[:, 0]
                  for start in range(0, len(inputs), batch_size)]
    return torch.cat(values).double().numpy()


def train_actor_critic(
    policy,
    value_network,
    task,
    iterations,
    episodes_per_iteration,
    gamma,
    lam,
    learning_rate,
    seed,
    value_weight=0.5,
    entropy_weight=0.01,
    weight_decay=0.01,
    clip_norm=1.0,
    iteration_callbacks=(),
    episode_callbacks=(),
):
    """Train ``policy`` (the actor) and ``value_network`` (the critic) in place
    with the advantage actor-critic.

    Given: the optimizer (AdamW for the parameters of both networks), the
    random generator of the actions, the rollouts of every iteration
    (``rl.tasks.sample_rollouts``), their steps as one batch and the values
    the critic predicts for them before the step (``predict_values``). Your
    part, for every iteration:

        1. the GAE advantages of every episode (``gae_advantages`` with the
           values of its steps), put together in the order of the rollouts
        2. the targets of the critic: the advantages plus the values
        3. normalize the advantages (not the targets): subtract their mean,
           divide by their standard deviation plus ``1e-8``
        4. one ``actor_critic_step`` on all the steps of the iteration

    Parameters
    ----------
    policy, value_network, task, iterations, episodes_per_iteration, gamma,
    learning_rate, seed, weight_decay, clip_norm, iteration_callbacks,
    episode_callbacks
        As in ``rl.policy_gradient.train_policy_gradient``.
    lam : float
        GAE parameter.
    value_weight, entropy_weight : float
        As in ``actor_critic_step``.

    Returns
    -------
    list of float
        Mean total reward of the rollouts of every iteration.
    """
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        list(policy.parameters()) + list(value_network.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history = []
    for iteration in range(iterations):
        rollouts = tasks.sample_rollouts(
            task, policy, iteration, episodes_per_iteration, generator, episode_callbacks)
        inputs, actions, legal_masks = tasks.stack_rollouts(task, rollouts)
        values = predict_values(value_network, inputs)
        # The values of every episode: its steps are a slice of the batch.
        ends = np.cumsum([len(rollout["actions"]) for rollout in rollouts])
        rollout_values = np.split(values, ends[:-1])
        loss = 0.0
        ## YOUR CODE HERE
        # -- start --
        advantages = np.concatenate([
            gae_advantages(rollout["rewards"], rollout_value, gamma, lam)
            for rollout, rollout_value in zip(rollouts, rollout_values)])
        targets = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        loss = actor_critic_step(
            policy, value_network, optimizer, inputs, actions, advantages, targets,
            legal_masks=legal_masks, value_weight=value_weight,
            entropy_weight=entropy_weight, clip_norm=clip_norm)
        # -- end --
        history.append(tasks.mean_return(rollouts))
        for callback in iteration_callbacks:
            callback(iteration + 1, history[-1], loss)
    return history


def one_step_targets(rewards, values, lengths, gamma):
    """Bootstrapped (one-step) targets ``r_t + gamma * V(s_{t+1})`` of every step.

    The steps of several episodes come one after another; ``lengths`` holds
    the number of steps of every episode. After the last step of an episode
    there is nothing more to come: its ``V(s_{t+1})`` is 0. (An episode cut
    off at the time limit is treated the same way, a simplification.)

    Parameters
    ----------
    rewards : torch.Tensor
        ``r_t`` of every step, shape ``(N,)``.
    values : torch.Tensor
        ``V(s_t)`` of every step, shape ``(N,)``.
    lengths : sequence of int
        Steps of every episode; they sum to ``N``.
    gamma : float
        Discount factor.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)``, constants (no gradient flows out of them).

    Examples
    --------
    >>> one_step_targets(torch.tensor([1.0, 0.0, 2.0]), torch.tensor([5.0, 3.0, 4.0]), [2, 1], gamma=0.5)
    tensor([2.5000, 0.0000, 2.0000])
    """
    targets = torch.zeros_like(rewards)
    ## YOUR CODE HERE
    # The value of the next step of the same episode, 0 after its last step
    # -- start --
    next_values = torch.cat([torch.cat([part[1:], part.new_zeros(1)])
                             for part in torch.split(values, list(lengths))])
    targets = rewards + gamma * next_values
    # -- end --
    return targets.detach()
