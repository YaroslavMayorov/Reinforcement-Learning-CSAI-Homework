"""Q-learning: a network learns the value Q(s, a) of every action from a replay buffer.

DQN learns from old transitions as well as new ones: the target of a
transition ``(s, a, r, s')`` only needs ``Q(s', .)`` of the next state, not
the policy that chose ``a``, so no importance ratios are needed. A *target
network*, a copy of the Q-network updated every few hundred steps, keeps the
targets from moving with every gradient step.
"""
import collections
import copy
import random

import numpy as np
import torch
from torch import nn

from . import utils
from ..torch_threads import single_thread


class ReplayBuffer:
    """The last ``capacity`` transitions, sampled uniformly for training.

    Observations are kept as the task returns them (compact: Go boards,
    Crafter maps and features); ``task.encode`` turns a sampled batch into
    network inputs.
    """

    def __init__(self, capacity, seed=0):
        self.capacity = capacity
        self.transitions = []
        self.position = 0
        self.random = random.Random(seed)

    def __len__(self):
        return len(self.transitions)

    def add(self, observation, action, reward, next_observation, done, next_legal_mask, discount,
            legal_mask=None):
        """Store one (n-step) transition; ``discount`` multiplies ``Q(next_observation)`` in its target.

        ``legal_mask`` (of ``observation``) is kept for learners that need it
        (the actor of ``q_actor_critic``); DQN does not.
        """
        transition = (observation, int(action), float(reward), next_observation, bool(done), next_legal_mask,
                      float(discount), legal_mask)
        if len(self.transitions) < self.capacity:
            self.transitions.append(transition)
        else:
            self.transitions[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """A list of ``batch_size`` transitions, drawn uniformly with replacement."""
        return [self.transitions[self.random.randrange(len(self.transitions))] for _ in range(batch_size)]


def n_step_return(rewards, gamma):
    """Discounted sum of the rewards of an n-step transition and the discount after it.

    ``rewards`` are the ``m`` rewards from the step of the transition on
    (``m = n``, or fewer when the episode ended first). Returns
    ``(r_0 + gamma r_1 + ... + gamma^(m-1) r_(m-1), gamma^m)``: the reward
    part of the target and the factor of ``Q(s_m, .)`` in it.

    Examples
    --------
    >>> n_step_return([1.0, 2.0, 4.0], gamma=0.5)
    (3.0, 0.125)
    """
    total, discount = 0.0, 1.0
    ## YOUR CODE HERE
    # -- start --
    for reward in rewards:
        total += discount * reward
        discount *= gamma
    # -- end --
    return total, discount


def q_targets(rewards, next_q_target, next_q_online, dones, gamma, double):
    """Targets ``r + gamma * Q(s', a')`` of a batch of transitions.

    - DQN (``double=False``): ``a'`` is the best action of the target
      network, ``max_a' Q_target(s', a')``;
    - double DQN (``double=True``): ``a'`` is the best action of the online
      network, ``argmax_a' Q(s', a')``, valued by the target network,
      ``Q_target(s', a')``. The max of noisy estimates is biased upwards;
      choosing with one network and valuing with the other removes most of
      that bias.

    After the last step of an episode (``dones``) there is no ``s'``: the
    target is the reward alone. Illegal actions must already be masked in
    both ``next_q`` (``utils.mask_logits``).

    Parameters
    ----------
    rewards, dones : torch.Tensor
        Shape ``(N,)``; ``dones`` boolean.
    next_q_target, next_q_online : torch.Tensor
        ``Q(s', .)`` of the target and of the online network, ``(N, A)``.
    gamma : float or torch.Tensor
        Discount factor of ``Q(s', .)``; for n-step transitions a tensor
        ``(N,)`` of ``gamma^m`` (``n_step_return``) and ``rewards`` their
        discounted sums.
    double : bool
        Double DQN instead of DQN.

    Returns
    -------
    torch.Tensor
        Shape ``(N,)``, constants.

    Examples
    --------
    >>> target_q = torch.tensor([[1.0, 5.0], [2.0, 0.0]])
    >>> online_q = torch.tensor([[3.0, 0.0], [2.0, 0.0]])
    >>> q_targets(torch.tensor([1.0, 1.0]), target_q, online_q, torch.tensor([False, True]), 0.5, double=False)
    tensor([3.5000, 1.0000])
    >>> q_targets(torch.tensor([1.0, 1.0]), target_q, online_q, torch.tensor([False, True]), 0.5, double=True)
    tensor([1.5000, 1.0000])
    """
    targets = rewards.clone()
    ## YOUR CODE HERE
    # -- start --
    if double:
        best = next_q_online.argmax(dim=1, keepdim=True)
        next_values = next_q_target.gather(1, best)[:, 0]
    else:
        next_values = next_q_target.max(dim=1).values
    targets = rewards + gamma * next_values * (~dones).float()
    # -- end --
    return targets.detach()


def epsilon_greedy(q_values, epsilon, legal_mask, generator):
    """With probability ``epsilon`` a random legal action, otherwise the best one.

    Parameters
    ----------
    q_values : torch.Tensor
        ``Q(s, .)`` of one state, shape ``(A,)``.
    epsilon : float
        Probability of exploring.
    legal_mask : numpy.ndarray or None
        Boolean ``(A,)``, ``None`` if every action is legal.
    generator : torch.Generator
        Source of the random choices.

    Returns
    -------
    int
    """
    action = 0
    ## YOUR CODE HERE
    # -- start --
    legal = (torch.ones(len(q_values), dtype=torch.bool) if legal_mask is None
             else torch.as_tensor(legal_mask, dtype=torch.bool))
    if float(torch.rand(1, generator=generator)) < epsilon:
        choices = legal.nonzero()[:, 0]
        action = int(choices[torch.randint(len(choices), (1,), generator=generator)])
    else:
        action = int(q_values.masked_fill(~legal, utils.ILLEGAL_LOGIT).argmax())
    # -- end --
    return action


def boltzmann(q_values, temperature, legal_mask, generator):
    """Sample an action from ``softmax(Q(s, .) / temperature)`` over the legal actions.

    A low temperature almost always takes the best action, a high one is
    almost uniform; unlike epsilon-greedy, a nearly-best action is explored
    much more often than a clearly bad one.
    """
    action = 0
    ## YOUR CODE HERE
    # -- start --
    logits = utils.mask_logits(q_values[None] / temperature, None if legal_mask is None else legal_mask[None])[0]
    action = int(torch.multinomial(torch.softmax(logits, dim=0), 1, generator=generator))
    # -- end --
    return action


def train_dqn(
    q_network,
    task,
    double,
    exploration,
    exploration_value,
    environment_steps,
    gamma,
    learning_rate,
    seed,
    batch_size=64,
    buffer_size=20000,
    train_every=4,
    target_every=250,
    warmup=1000,
    return_scale=1.0,
    clip_norm=1.0,
    device=None,
    episode_callbacks=(),
    n_steps=1,
    step_callbacks=(),
):
    """Train ``q_network`` in place with (double) DQN from a replay buffer.

    The agent plays ``environment_steps`` steps on the CPU, episode after
    episode (episode ``k`` in the world of seed ``k``), choosing every
    action with ``exploration`` (``"epsilon"``: ``epsilon_greedy`` with
    ``exploration_value`` as epsilon; ``"boltzmann"``: ``boltzmann`` with it as
    the temperature). Every transition goes into the buffer. After
    ``warmup`` steps, every ``train_every`` steps make one gradient step on a
    batch from the buffer (on ``device``): the squared error between
    ``Q(s, a)`` and ``q_targets``; every ``target_every`` gradient steps the
    target network becomes a copy of the online one. The rewards are
    multiplied by ``return_scale`` for training (as in ``train_off_policy``).

    With ``n_steps > 1`` every transition looks ``n_steps`` steps ahead: its
    reward is the discounted sum of the next ``n_steps`` rewards and its
    target values the state ``n_steps`` later (``n_step_return``); a final
    reward then reaches the moves before it ``n_steps`` times faster.

    ``step_callbacks`` are called as ``callback(gradient_steps)`` after every
    gradient step; the network may be on ``device`` then, so a callback that
    plays should use a CPU copy of it (``copy.deepcopy(...).cpu()``).

    Returns
    -------
    dict
        ``"episode_return"`` (unscaled) and ``"training_steps"`` (gradient
        steps made when the episode ended), one entry per finished episode.
    """
    if exploration not in ("epsilon", "boltzmann"):
        raise ValueError(f"exploration must be 'epsilon' or 'boltzmann', got {exploration!r}")
    choose = epsilon_greedy if exploration == "epsilon" else boltzmann
    original_device = next(q_network.parameters()).device
    device = original_device if device is None else torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    buffer = ReplayBuffer(buffer_size, seed=seed)
    target_network = copy.deepcopy(q_network).eval()
    q_network.eval()
    optimizer = torch.optim.AdamW(q_network.parameters(), lr=learning_rate)
    history = {"episode_return": [], "training_steps": []}

    episode, gradient_steps, episode_return = 0, 0, 0.0
    observation = task.reset(episode)
    window = collections.deque()   # the last n_steps (observation, action, reward) of the episode
    for step in range(environment_steps):
        legal_mask = task.legal_mask(observation)
        q_network.to(original_device)
        with torch.no_grad(), single_thread():
            q_values = q_network(task.encode([observation]))[0]
        action = choose(q_values, exploration_value, legal_mask, generator)
        next_observation, reward, done = task.step(action)
        window.append((observation, action, reward))
        next_mask = task.legal_mask(next_observation)
        # A full window gives the transition of its first step; at the end of the episode every
        # step still in the window gives its (shorter) transition.
        while window and (len(window) == n_steps or done):
            total, discount = n_step_return([item[2] for item in window], gamma)
            buffer.add(window[0][0], window[0][1], total, next_observation, done, next_mask, discount)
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
        q_network.to(device)
        target_network.to(device)
        batch = buffer.sample(batch_size)
        states = task.encode([transition[0] for transition in batch]).to(device)
        next_states = task.encode([transition[3] for transition in batch]).to(device)
        actions = torch.tensor([transition[1] for transition in batch], device=device)
        rewards = torch.tensor([transition[2] for transition in batch], device=device) * return_scale
        dones = torch.tensor([transition[4] for transition in batch], device=device)
        discounts = torch.tensor([transition[6] for transition in batch], device=device)
        next_masks = None
        if batch[0][5] is not None:
            next_masks = torch.as_tensor(np.stack([transition[5] for transition in batch])).to(device)
        with torch.no_grad():
            next_q_target = utils.mask_logits(target_network(next_states), next_masks)
            next_q_online = utils.mask_logits(q_network(next_states), next_masks)
            targets = q_targets(rewards, next_q_target, next_q_online, dones, discounts, double)
        q_taken = q_network(states).gather(1, actions[:, None])[:, 0]
        loss = ((q_taken - targets) ** 2).mean()
        if not loss.requires_grad:
            continue  # a network without trainable outputs yet (an unfinished ConvNet)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=clip_norm)
        optimizer.step()
        gradient_steps += 1
        if gradient_steps % target_every == 0:
            target_network.load_state_dict(q_network.state_dict())
        for callback in step_callbacks:
            callback(gradient_steps)
    q_network.to(original_device)
    return history


def evaluate_q(task, q_network, seeds, exploration, value, seed=0):
    """Play one episode per seed with ``exploration`` (``"epsilon"`` or ``"boltzmann"``).

    Returns ``{"mean_return", "mean_steps", "win_rate"}``; ``win_rate`` is
    the share of episodes whose last reward is positive (a won game in Go).
    """
    choose = epsilon_greedy if exploration == "epsilon" else boltzmann
    generator = torch.Generator().manual_seed(seed)
    q_network.eval()
    returns, steps, wins = [], [], []
    with torch.no_grad(), single_thread():
        for episode_seed in seeds:
            observation, done, rewards = task.reset(int(episode_seed)), False, []
            while not done:
                q_values = q_network(task.encode([observation]))[0]
                action = choose(q_values, value, task.legal_mask(observation), generator)
                observation, reward, done = task.step(action)
                rewards.append(reward)
            returns.append(sum(rewards))
            steps.append(len(rewards))
            wins.append(rewards[-1] > 0)
    return {"mean_return": float(np.mean(returns)), "mean_steps": float(np.mean(steps)),
            "win_rate": float(np.mean(wins))}
