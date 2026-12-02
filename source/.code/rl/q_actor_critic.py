"""Off-policy actor-critic with a Q-function, learned from a replay buffer.

The critic learns ``Q(s, a)`` with the *expected* target
``r + gamma * sum_a' pi(a'|s') Q_target(s', a')``: it values the next state
under the current policy, so transitions played by older policies are as
good as new ones and need no importance ratios. The actor maximizes
``sum_a pi(a|s) Q(s, a)`` at states from the buffer: it moves probability
to the actions the critic values most.
"""
import collections
import copy

import numpy as np
import torch
from torch import nn

from . import q_learning, utils
from ..torch_threads import single_thread


def expected_q_targets(rewards, next_q_target, next_logits, dones, discounts):
    """Targets ``r + discount * sum_a' pi(a'|s') Q_target(s', a')`` of a batch.

    Parameters
    ----------
    rewards, discounts : torch.Tensor
        Shape ``(N,)``: the (n-step) rewards and the factors ``gamma^m``.
    next_q_target : torch.Tensor
        ``Q_target(s', .)``, shape ``(N, A)``.
    next_logits : torch.Tensor
        The policy's logits at ``s'``, shape ``(N, A)``, illegal actions masked.
    dones : torch.Tensor
        Boolean ``(N,)``: no ``s'`` after the last step, the target is the reward.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)``, constants.

    Examples
    --------
    >>> expected_q_targets(torch.tensor([1.0]), torch.tensor([[2.0, 4.0]]), torch.zeros(1, 2),
    ...                    torch.tensor([False]), torch.tensor([0.5]))
    tensor([2.5000])
    """
    targets = rewards.clone()
    ## YOUR CODE HERE
    # pi(.|s') = softmax of the logits; the expected Q is the sum of pi * Q_target
    # -- start --
    probabilities = torch.softmax(next_logits, dim=1)
    # Masked actions have probability 0; their (masked) Q must not turn 0 * -1e9 into a large number.
    next_values = (probabilities * next_q_target.clamp(min=-1e6)).sum(dim=1)
    targets = rewards + discounts * next_values * (~dones).float()
    # -- end --
    return targets.detach()


def actor_loss(logits, q_values, entropy_weight=0.01):
    """Minus the expected Q of the policy, minus an entropy bonus.

    ``L = -mean_s [ sum_a pi(a|s) Q(s, a) + entropy_weight * H(pi(.|s)) ]``
    with ``pi = softmax(logits)``; ``q_values`` are constants (detached), so
    only the policy learns from this loss. The entropy keeps some randomness,
    so that the actor keeps exploring.

    Examples
    --------
    >>> actor_loss(torch.zeros(1, 2), torch.tensor([[1.0, 3.0]]), entropy_weight=0.0)
    tensor(-2.)
    """
    loss = logits.sum() * 0
    ## YOUR CODE HERE
    # -- start --
    probabilities = torch.softmax(logits, dim=1)
    log_probabilities = torch.log_softmax(logits, dim=1)
    expected_q = (probabilities * q_values.detach().clamp(min=-1e6)).sum(dim=1)
    entropy = -(probabilities * log_probabilities).sum(dim=1)
    loss = -(expected_q + entropy_weight * entropy).mean()
    # -- end --
    return loss


def train_q_actor_critic(
    policy,
    q_network,
    task,
    environment_steps,
    gamma,
    learning_rate,
    seed,
    batch_size=64,
    buffer_size=20000,
    train_every=4,
    target_every=250,
    warmup=1000,
    n_steps=1,
    entropy_weight=0.01,
    return_scale=1.0,
    clip_norm=1.0,
    device=None,
    episode_callbacks=(),
    step_callbacks=(),
):
    """Train ``policy`` (actor) and ``q_network`` (critic) in place from a replay buffer.

    Given (no student part here): the policy plays ``environment_steps``
    steps on the CPU, sampling its actions, episode ``k`` in the world of seed
    ``k``; the transitions (n-step, ``q_learning.n_step_return``) go into a
    replay buffer. After ``warmup`` steps, every ``train_every`` steps, on a
    batch from the buffer (on ``device``):

    1. the critic: squared error between ``Q(s, a)`` and
       ``expected_q_targets`` (target network for ``Q(s', .)``, current
       policy for ``pi(.|s')``);
    2. the actor: ``actor_loss`` at the states of the batch with the
       critic's ``Q(s, .)``;

    every ``target_every`` gradient steps the target network is refreshed.
    The n-step rewards come from the policy that played them, without a
    correction: a small bias for long windows.

    Returns
    -------
    dict
        ``"episode_return"`` (unscaled) and ``"training_steps"``, one entry per
        finished episode (as ``q_learning.train_dqn``).
    """
    original_device = next(policy.parameters()).device
    device = original_device if device is None else torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    buffer = q_learning.ReplayBuffer(buffer_size, seed=seed)
    target_network = copy.deepcopy(q_network).eval()
    policy.eval()
    q_network.eval()
    critic_optimizer = torch.optim.AdamW(q_network.parameters(), lr=learning_rate)
    actor_optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)
    history = {"episode_return": [], "training_steps": []}

    episode, gradient_steps, episode_return = 0, 0, 0.0
    observation = task.reset(episode)
    window = collections.deque()
    for step in range(environment_steps):
        legal_mask = task.legal_mask(observation)
        policy.to(original_device)
        with torch.no_grad(), single_thread():
            logits = policy(task.encode([observation]))
            logits = utils.mask_logits(logits, None if legal_mask is None else legal_mask[None])[0]
        action = int(torch.multinomial(torch.softmax(logits, dim=0), 1, generator=generator))
        next_observation, reward, done = task.step(action)
        window.append((observation, action, reward, legal_mask))
        next_mask = task.legal_mask(next_observation)
        while window and (len(window) == n_steps or done):
            total, discount = q_learning.n_step_return([item[2] for item in window], gamma)
            buffer.add(window[0][0], window[0][1], total, next_observation, done, next_mask, discount,
                       legal_mask=window[0][3])
            window.popleft()
        episode_return += reward
        observation = next_observation
        if done:
            history["episode_return"].append(episode_return)
            history["training_steps"].append(gradient_steps)
            for callback in episode_callbacks:
                callback(len(history["episode_return"]), episode_return)
            episode, episode_return = episode + 1, 0.0
            observation = task.reset(episode)

        if step < warmup or step % train_every:
            continue
        policy.to(device)
        q_network.to(device)
        target_network.to(device)
        batch = buffer.sample(batch_size)
        states = task.encode([transition[0] for transition in batch]).to(device)
        next_states = task.encode([transition[3] for transition in batch]).to(device)
        actions = torch.tensor([transition[1] for transition in batch], device=device)
        rewards = torch.tensor([transition[2] for transition in batch], device=device) * return_scale
        dones = torch.tensor([transition[4] for transition in batch], device=device)
        discounts = torch.tensor([transition[6] for transition in batch], device=device)
        masks = next_masks = None
        if batch[0][5] is not None:
            next_masks = torch.as_tensor(np.stack([transition[5] for transition in batch])).to(device)
            masks = torch.as_tensor(np.stack([transition[7] for transition in batch])).to(device)

        with torch.no_grad():
            next_q = utils.mask_logits(target_network(next_states), next_masks)
            next_logits = utils.mask_logits(policy(next_states), next_masks)
            targets = expected_q_targets(rewards, next_q, next_logits, dones, discounts)
        q_values = q_network(states)
        critic_loss = ((q_values.gather(1, actions[:, None])[:, 0] - targets) ** 2).mean()
        loss = critic_loss + actor_loss(utils.mask_logits(policy(states), masks),
                                        utils.mask_logits(q_values.detach(), masks), entropy_weight)
        if not loss.requires_grad:
            continue  # networks without trainable outputs yet (an unfinished ConvNet)
        critic_optimizer.zero_grad()
        actor_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=clip_norm)
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=clip_norm)
        critic_optimizer.step()
        actor_optimizer.step()
        gradient_steps += 1
        if gradient_steps % target_every == 0:
            target_network.load_state_dict(q_network.state_dict())
        for callback in step_callbacks:
            callback(gradient_steps)
    policy.to(original_device)
    q_network.to(original_device)
    return history
