"""Environments for learning from rewards, and the episodes played in them.

Every task has the same small interface, so that one training loop fits all
of them:

- ``reset(seed)`` starts an episode and returns the first observation;
- ``step(action)`` returns ``(observation, reward, done)``;
- ``encode(observations)`` turns a list of observations into the input of
  the networks;
- ``legal_mask(observation)`` tells which actions may be chosen, or is
  ``None`` if all of them may.
"""

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch

from ..networks.crafter import utils as crafter_utils
from ..networks.go import utils as go_utils
from ..progress import ProgressBar
from ..simulators import crafter_env, go_env, pachi
from ..torch_threads import single_thread
from . import utils


class GoTask:
    """Go on a 9x9 board against the bot of ``go_env``.

    The bot plays at random, but captures stones when it can and never fills
    its own eyes. The agent is black on even seeds and white on odd seeds.

    Reward: zero until the game ends, then the signed area-score margin
    (including komi) divided by ``SCORE_SCALE``. The sign tells whether the
    agent won; the magnitude tells by how much.
    """

    num_actions = go_env.NUM_ACTIONS
    SCORE_SCALE = go_env.NUM_POINTS + go_env.KOMI

    def __init__(self):
        self._env = go_env.GoEnv()

    def reset(self, seed):
        return self._env.reset(seed)

    def step(self, action):
        board, done = self._env.step(action)
        reward = self._env.agent_margin() / self.SCORE_SCALE if done else 0.0
        return board, reward, done

    def encode(self, observations):
        """Boards and two scalar features as ``(N, 3, 9, 9)`` tensors."""
        return go_utils.encode_observations(observations)

    def legal_mask(self, observation):
        return go_env.legal_mask(observation)


class RandomGoOpponent:
    """The existing random Go bot, which prefers captures and avoids eyes."""

    def reset(self, seed):
        self._random = np.random.default_rng(int(seed) + 2_000_000)

    def __call__(self, board):
        return go_env.opponent_action(board, self._random)


class PachiGoOpponent:
    """A stateful Pachi player; every learner move must reach its board."""

    def __init__(self, playouts=500):
        self.playouts = playouts

    def reset(self, seed):
        self._player = pachi.PachiPlayer(
            size=go_env.BOARD_SIZE, komi=go_env.KOMI,
            playouts=self.playouts, seed=int(seed), resign_threshold=0.0)

    def observe_agent_move(self, action):
        self._player.play(pachi.PASS if action == go_env.PASS else action)

    def __call__(self, board):
        action = self._player.genmove()
        if action == pachi.RESIGN:
            raise RuntimeError('Pachi resigned despite resign_threshold=0')
        return go_env.PASS if action == pachi.PASS else action


def _opponent_label(opponent):
    if opponent is None:
        return 'self'
    if isinstance(opponent, RandomGoOpponent):
        return 'random'
    if isinstance(opponent, PachiGoOpponent):
        return f'pachi {opponent.playouts}'
    return type(opponent).__name__


class SelfPlayGoTask(GoTask):
    """Play Go against a frozen learner copy or a selected opponent.

    ``set_opponent`` copies the learner when self-play is requested.
    ``use_opponent`` selects one opponent for a complete game. Only learner
    actions enter the PPO dataset.
    """

    def __init__(self):
        self._opponent_policy = None
        self._active_policy = None
        self._opponent_generator = None
        self._env = go_env.GoEnv(opponent=self._opponent_action)

    def set_opponent(self, policy):
        """Freeze the current CPU policy for the next rollout batch."""
        self._opponent_policy = copy.deepcopy(policy).cpu().eval()
        self.use_opponent()

    def use_opponent(self, opponent=None):
        """Select the learner snapshot, a frozen policy, or another Go player."""
        self._active_policy = self._opponent_policy if opponent is None else opponent
        callback = (self._opponent_action if isinstance(self._active_policy, torch.nn.Module)
                    else self._active_policy)
        self._env = go_env.GoEnv(opponent=callback)

    def reset(self, seed):
        if self._active_policy is None:
            raise RuntimeError('select an opponent before sampling Go games')
        self._opponent_generator = torch.Generator().manual_seed(int(seed) + 1_000_000)
        return super().reset(seed)

    def _opponent_action(self, observation):
        with torch.no_grad():
            logits = self._active_policy(self.encode([observation]))
            logits = utils.mask_logits(logits, self.legal_mask(observation)[None])[0]
            probabilities = torch.softmax(logits, dim=-1)
            return int(torch.multinomial(
                probabilities, 1, generator=self._opponent_generator))


class CrafterTask:
    """Crafter, the world of ``crafter_env`` (until death or 10,000 steps).

    Reward of a step: the increase of ``crafter_env.log_return``, the sum of
    ``log(1 + T)`` over everything the agent has accumulated (vitals and items
    held, summed over the steps; all achievements counted); the same reward as
    ``crafter_env.evaluate_policy``.
    ``reached_goals`` still reports the goals of ``crafter_env.GOALS``.
    """

    num_actions = crafter_env.NUM_ACTIONS

    def __init__(self, length=crafter_env.EPISODE_LENGTH):
        self._env = crafter_env.CrafterEnv(length=length)
        self._goals = 0

    def reset(self, seed):
        observation = self._env.reset(seed)
        self._goals = self._env.reached_goals()
        return observation

    def step(self, action):
        maps, features, done = self._env.step(action)
        self._goals = self._env.reached_goals()
        return (maps, features), self._env.step_rewards()[-1], done

    def reached_goals(self):
        """Goals of ``crafter_env.GOALS`` reached in the current episode."""
        return self._env.reached_goals()

    def encode(self, observations):
        """Observations as the ``(N, NUM_CHANNELS, 9, 9)`` images the Crafter networks read."""
        maps = np.stack([observation[0] for observation in observations])
        features = np.stack([observation[1] for observation in observations])
        return crafter_utils.encode_observation(maps, features)

    def legal_mask(self, observation):
        return None


def sample_rollout(task, policy, seed, generator, *, prepared=False):
    """Play one episode, sampling every action from the policy.

    The policy is put in evaluation mode. Illegal actions are never sampled.

    Parameters
    ----------
    task : GoTask, SelfPlayGoTask or CrafterTask
        The environment.
    policy : torch.nn.Module
        Maps encoded observations to the logits of all actions.
    seed : int
        Seed of the episode (the world, the colors, the bot).
    generator : torch.Generator
        Source of the random choices of the actions.
    prepared : bool
        The caller has already put the shared policy in evaluation mode and
        limited PyTorch to one CPU thread. Used by parallel rollout workers.

    Returns
    -------
    dict
        One entry per step: ``"observations"`` (list), ``"actions"`` (int64
        array), ``"log_probabilities"`` (float64 array: ``log pi(a_t | s_t)``
        of every played action, under the policy that played it, illegal
        actions masked), ``"rewards"`` (float64 array) and ``"legal_masks"``
        (boolean array of shape ``(T, num_actions)``, or ``None`` if every
        action is always legal).
    """
    if not prepared:
        policy.eval()
    observation = task.reset(seed)
    observations, actions, log_probabilities, rewards, masks = [], [], [], [], []
    done = False
    with torch.no_grad(), (nullcontext() if prepared else single_thread()):
        while not done:
            logits = policy(task.encode([observation]))[0]
            mask = task.legal_mask(observation)
            if mask is not None:
                logits = utils.mask_logits(logits[None], mask[None])[0]
                masks.append(mask)
            probabilities = torch.softmax(logits, dim=-1)
            action = int(torch.multinomial(probabilities, 1, generator=generator))
            next_observation, reward, done = task.step(action)
            observations.append(observation)
            actions.append(action)
            log_probabilities.append(float(torch.log_softmax(logits, dim=-1)[action]))
            rewards.append(reward)
            observation = next_observation
    return {
        "observations": observations,
        "actions": np.array(actions, dtype=np.int64),
        "log_probabilities": np.array(log_probabilities, dtype=np.float64),
        "rewards": np.array(rewards, dtype=np.float64),
        "legal_masks": np.stack(masks) if masks else None,
    }


def sample_rollouts(task, policy, iteration, episodes_per_iteration, generator,
                    episode_callbacks=(), opponents=(), max_workers=1,
                    rollout_callbacks=()):
    """Play the episodes of one training iteration with ``sample_rollout``.

    Episode ``k`` of iteration ``iteration`` (counted from 0) is played in
    the world of the seed ``iteration * episodes_per_iteration + k``, so that
    every iteration sees new worlds and two runs see the same ones.

    Parameters
    ----------
    task, policy, generator
        As in ``sample_rollout``.
    iteration : int
        Number of the iteration, from 0.
    episodes_per_iteration : int
        Episodes to play.
    episode_callbacks : sequence of callable
        Called in order as ``callback(num_episodes, episode_return)`` after
        every episode: the episodes played in the training so far (counted
        over all iterations) and the total reward of the episode.
    opponents : sequence, optional
        For ``SelfPlayGoTask``, policy networks or Go opponent objects. Policy
        networks are copied once per batch before any games are sampled.
        Each game picks equally among the listed opponents. Empty preserves
        self-play for callers that request no opponents. Other tasks require
        an empty sequence.
    max_workers : int
        Number of concurrent games. The default keeps the original sequential
        random sequence. Parallel games require a Go task; each gets its own
        environment and action generator. Results and callbacks stay ordered.
    rollout_callbacks : sequence of callable
        Called as ``callback(num_episodes, rollout)`` after each game. Go
        rollouts include the selected ``opponent`` label.

    Returns
    -------
    list of dict
        The rollouts, see ``sample_rollout``.
    """
    opponents = () if opponents is None else tuple(opponents)
    if opponents and not isinstance(task, SelfPlayGoTask):
        raise ValueError('opponents require SelfPlayGoTask')
    if isinstance(task, SelfPlayGoTask):
        if not opponents or any(opponent is None for opponent in opponents):
            task.set_opponent(policy)
        opponents = tuple(
            copy.deepcopy(opponent).cpu().eval()
            if isinstance(opponent, torch.nn.Module) else opponent
            for opponent in opponents)
    if max_workers < 1:
        raise ValueError('max_workers must be positive')
    if max_workers > 1:
        if not isinstance(task, GoTask):
            raise ValueError('parallel rollouts require a Go task')
        policy.eval()
        choices = (torch.randint(len(opponents), (episodes_per_iteration,),
                                 generator=generator).tolist() if opponents
                   else [-1] * episodes_per_iteration)
        action_seeds = torch.randint(
            2**31, (episodes_per_iteration,), generator=generator).tolist()

        def play_one(episode):
            local_task = copy.copy(task)
            label = 'random'
            if isinstance(task, SelfPlayGoTask):
                choice = choices[episode]
                opponent = None if choice < 0 else opponents[choice]
                label = _opponent_label(opponent)
                if opponent is not None and not isinstance(opponent, torch.nn.Module):
                    opponent = copy.copy(opponent)
                local_task.use_opponent(opponent)
            else:
                local_task._env = go_env.GoEnv()
            number = iteration * episodes_per_iteration + episode
            local_generator = torch.Generator().manual_seed(action_seeds[episode])
            rollout = sample_rollout(local_task, policy, seed=number,
                                     generator=local_generator, prepared=True)
            rollout['opponent'] = label
            return rollout

        rollouts = []
        with single_thread(), ThreadPoolExecutor(max_workers=max_workers) as pool:
            for episode, rollout in enumerate(pool.map(play_one, range(episodes_per_iteration))):
                rollouts.append(rollout)
                number = iteration * episodes_per_iteration + episode + 1
                for callback in episode_callbacks:
                    callback(number, float(rollout['rewards'].sum()))
                for callback in rollout_callbacks:
                    callback(number, rollout)
        return rollouts
    rollouts = []
    for episode in range(episodes_per_iteration):
        number = iteration * episodes_per_iteration + episode
        opponent = None
        if isinstance(task, SelfPlayGoTask):
            choice = int(torch.randint(
                len(opponents), (1,), generator=generator)) if opponents else -1
            opponent = None if choice < 0 else opponents[choice]
            task.use_opponent(opponent)
        rollout = sample_rollout(task, policy, seed=number, generator=generator)
        if isinstance(task, GoTask):
            rollout['opponent'] = (_opponent_label(opponent)
                                   if isinstance(task, SelfPlayGoTask) else 'random')
        rollouts.append(rollout)
        for callback in episode_callbacks:
            callback(number + 1, float(rollout["rewards"].sum()))
        for callback in rollout_callbacks:
            callback(number + 1, rollout)
    return rollouts


def stack_rollouts(task, rollouts):
    """All steps of several rollouts as one batch, in rollout order.

    Returns
    -------
    tuple
        ``(inputs, actions, legal_masks)``: the encoded observations
        (``task.encode``), the actions (int64 array) and the legal masks
        (boolean array of shape ``(N, num_actions)``, or ``None`` if every
        action is legal).
    """
    inputs = task.encode([observation for rollout in rollouts
                          for observation in rollout["observations"]])
    actions = np.concatenate([rollout["actions"] for rollout in rollouts])
    legal_masks = None
    if rollouts[0]["legal_masks"] is not None:
        legal_masks = np.concatenate([rollout["legal_masks"] for rollout in rollouts])
    return inputs, actions, legal_masks


def mean_return(rollouts):
    """Mean total reward of the rollouts."""
    return float(np.mean([rollout["rewards"].sum() for rollout in rollouts]))


# Keep existing lessons and external callers working with the old names.
sample_episode = sample_rollout
sample_episodes = sample_rollouts
stack_episodes = stack_rollouts


def evaluate(task, policy, seeds, seed=0, show_progress=True):
    """Test a policy: one episode per seed, the actions sampled from the policy.

    A policy trained from rewards is a distribution: it is tested as it
    played during the training, with sampled actions (``sample_rollout``).

    Parameters
    ----------
    task : GoTask or CrafterTask
        The environment.
    policy : torch.nn.Module
        Maps encoded observations to the logits of all actions.
    seeds : sequence of int
        One episode per seed.
    seed : int
        Seed of the random choices of the actions.
    show_progress : bool
        Show a progress bar of the episodes, the time left and the mean
        return so far.

    Returns
    -------
    dict
        ``"mean_return"`` and ``"mean_steps"`` over the episodes, and, for a
        task with goals (``CrafterTask``), ``"mean_goals"``: the goals reached
        per episode.
    """
    generator = torch.Generator().manual_seed(seed)
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test episodes", enabled=show_progress)
    returns, steps, goals = [], [], []
    for episode_seed in seeds:
        rollout = sample_rollout(task, policy, int(episode_seed), generator)
        returns.append(rollout["rewards"].sum())
        steps.append(len(rollout["actions"]))
        if hasattr(task, "reached_goals"):
            goals.append(task.reached_goals())
        bar.update(mean_return=f"{np.mean(returns):.3f}")
    result = {"mean_return": float(np.mean(returns)), "mean_steps": float(np.mean(steps))}
    if goals:
        result["mean_goals"] = float(np.mean(goals))
    return result
