"""Elo rating of a Go agent against a ladder of reference players.

Without a Go engine that has levels, the strength of an agent is measured
against players that we can build and control: a random player, the built-in
bot of ``go_env``, and players that run a number of random games per move
(flat Monte Carlo). More random games per move make a stronger player, so the
players form a ladder. All players, and the agent, play a round robin, and
``go_env.fit_elo`` turns the results into ratings. The rating is relative to
the ladder: the random player has rating 0.

The slow part, random games, is compiled with ``numba`` and uses the compiled
rules of ``go_env``.
"""

import concurrent.futures
import itertools
import os
from collections.abc import Callable, Mapping

import numpy as np
from numba import njit

from . import go_env

EMPTY = go_env.EMPTY
OWN = go_env.OWN
OPPONENT = go_env.OPPONENT
KO = go_env.KO
NUM_POINTS = go_env.NUM_POINTS
PASS = go_env.PASS
MAX_MOVES = go_env.MAX_MOVES

# The compiled rules. ``numba`` checks only this file when it reuses its cache,
# so after a change of these rules delete ``__pycache__`` of this folder.
_play = go_env._play
_is_own_eye = go_env._is_own_eye
_area_score = go_env._area_score
_to_kernel_board = go_env._to_kernel_board

DEFAULT_PLAYOUTS = (100, 300, 1000)

# A player is made for every game from a seed, so that the games can run in
# parallel and give the same result when they are repeated.
PlayerFactory = Callable[[int], Callable[[np.ndarray], int]]


@njit(cache=True, nogil=True)
def _random_move(board, color, ko, members, seen):
    """Play a random legal move that does not fill an own eye.

    Returns ``(point, ko_point)``; ``point`` is -1 if there is no such move.
    """
    start = np.random.randint(NUM_POINTS)
    for i in range(NUM_POINTS):
        point = (start + i) % NUM_POINTS
        if board[point] != EMPTY or point == ko:
            continue
        if _is_own_eye(board, point, color):
            continue
        is_legal, new_ko, _ = _play(board, point, color, members, seen)
        if is_legal:
            return point, new_ko
    return -1, -1


@njit(cache=True, nogil=True)
def _playout(board, color, ko):
    """Random game from a copy of ``board``; returns the score for ``OWN``."""
    board = board.copy()
    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    passes = 0
    for _ in range(MAX_MOVES):
        point, ko = _random_move(board, color, ko, members, seen)
        passes = passes + 1 if point < 0 else 0
        if passes == 2:
            break
        color = OWN + OPPONENT - color
    return _area_score(board)


@njit(cache=True, nogil=True)
def _random_point(board, ko, seed):
    np.random.seed(seed)
    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    point, _ = _random_move(board, OWN, ko, members, seen)
    return point


@njit(cache=True, nogil=True)
def _monte_carlo_point(board, ko, playouts, seed):
    """Point with the best share of won random games, or -1 to pass.

    The playouts are spread evenly over the points that are not an own eye.
    Komi is not counted: the player does not know its color.
    """
    np.random.seed(seed)
    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    candidates = np.empty(NUM_POINTS, np.int64)
    num_candidates = 0
    for point in range(NUM_POINTS):
        if board[point] != EMPTY or point == ko:
            continue
        if not _is_own_eye(board, point, OWN):
            candidates[num_candidates] = point
            num_candidates += 1
    games_per_point = max(1, playouts // max(num_candidates, 1))
    best_point = -1
    best_value = -1.0
    for i in range(num_candidates):
        after = board.copy()
        is_legal, new_ko, _ = _play(after, candidates[i], OWN, members, seen)
        if not is_legal:
            continue
        wins = 0.0
        for _ in range(games_per_point):
            score = _playout(after, OPPONENT, new_ko)
            wins += 1.0 if score > 0 else 0.5 if score == 0 else 0.0
        # The noise breaks ties between equal points at random.
        value = wins / games_per_point + 1e-6 * np.random.random()
        if value > best_value:
            best_value = value
            best_point = candidates[i]
    return best_point


@njit(cache=True, nogil=True)
def _candidate_points(board, color, ko, out, members, seen, trial):
    """Legal points of ``color`` that do not fill its own eye; their count.

    The points are written to ``out[:count]``.
    """
    count = 0
    for point in range(NUM_POINTS):
        if board[point] != EMPTY or point == ko:
            continue
        if _is_own_eye(board, point, color):
            continue
        trial[:] = board
        if _play(trial, point, color, members, seen)[0]:
            out[count] = point
            count += 1
    return count


@njit(cache=True, nogil=True)
def _uct_point(board, ko, playouts, exploration, seed):
    """Point chosen by a tree search over random games, or -1 to pass.

    Every random game starts with a walk down the tree that picks the child
    with the best upper confidence bound (UCB1); a leaf visited before gets
    its children. The point played most often from the root is chosen.
    Komi is not counted, as in ``_monte_carlo_point``.
    """
    np.random.seed(seed)
    # Every random game adds at most one set of children.
    capacity = 1 + NUM_POINTS * playouts
    move = np.full(capacity, -1, np.int16)
    child_start = np.zeros(capacity, np.int32)
    child_count = np.zeros(capacity, np.int16)
    visits = np.zeros(capacity, np.float64)
    wins = np.zeros(capacity, np.float64)  # for the player who made the move
    num_nodes = 1

    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    trial = np.empty_like(board)
    points = np.empty(NUM_POINTS, np.int64)
    path = np.empty(MAX_MOVES + 2, np.int64)
    current = np.empty_like(board)

    for _ in range(playouts):
        current[:] = board
        current_ko = ko
        color = OWN
        node = 0
        path[0] = 0
        depth = 1
        while True:
            if child_count[node] == 0:
                if visits[node] == 0 or depth > MAX_MOVES:
                    break
                count = _candidate_points(
                    current, color, current_ko, points, members, seen, trial
                )
                if count == 0:
                    points[0] = -1  # the only move is to pass
                    count = 1
                # Random order, so that the first unvisited child is random.
                np.random.shuffle(points[:count])
                child_start[node] = num_nodes
                child_count[node] = count
                move[num_nodes:num_nodes + count] = points[:count]
                num_nodes += count

            start = child_start[node]
            best = start
            best_value = -1.0
            log_visits = np.log(visits[node] + 1.0)
            for child in range(start, start + child_count[node]):
                if visits[child] == 0:
                    best = child
                    break
                value = wins[child] / visits[child] + exploration * np.sqrt(
                    log_visits / visits[child]
                )
                if value > best_value:
                    best_value = value
                    best = child
            node = best
            if move[node] < 0:
                current_ko = -1
            else:
                _, current_ko, _ = _play(
                    current, move[node], color, members, seen
                )
            color = OWN + OPPONENT - color
            path[depth] = node
            depth += 1

        score = _playout(current, color, current_ko)
        result = 1.0 if score > 0 else 0.5 if score == 0 else 0.0
        visits[0] += 1
        for i in range(1, depth):
            visits[path[i]] += 1
            # Odd depths are moves of the root player (OWN).
            wins[path[i]] += result if i % 2 == 1 else 1.0 - result

    best_point = -1
    most_visits = -1.0
    for child in range(child_start[0], child_start[0] + child_count[0]):
        if visits[child] > most_visits:
            most_visits = visits[child]
            best_point = move[child]
    return best_point


def random_player(seed: int) -> Callable[[np.ndarray], int]:
    """Player that plays random legal moves, but never fills its own eyes.

    Parameters
    ----------
    seed : int
        Seed of the moves.

    Returns
    -------
    callable
        Maps a board of shape ``(9, 9)`` (the point of view of the player to
        move) to an action. It passes if no such move exists.
    """
    seeds = np.random.default_rng(seed)

    def choose_action(board):
        cells, ko = _to_kernel_board(board)
        point = _random_point(cells, ko, int(seeds.integers(2**31)))
        return PASS if point < 0 else int(point)

    return choose_action


def bot_player(seed: int) -> Callable[[np.ndarray], int]:
    """The built-in opponent of ``go_env`` (``go_env.opponent_action``)."""
    random = np.random.default_rng(seed)
    return lambda board: go_env.opponent_action(board, random)


def monte_carlo_player(playouts: int) -> PlayerFactory:
    """Make the factory of players that play ``playouts`` random games per move.

    For every point the player plays the random games that follow the move,
    and chooses the point that wins most of them. The player is stronger when
    ``playouts`` is larger, and a move takes proportionally longer
    (``playouts = 1000`` is about 0.1 s).

    Parameters
    ----------
    playouts : int
        Number of random games per move, shared by all points.

    Returns
    -------
    callable
        ``factory(seed)`` gives a player like the one of ``random_player``.
    """
    def make_player(seed):
        seeds = np.random.default_rng(seed)

        def choose_action(board):
            cells, ko = _to_kernel_board(board)
            point = _monte_carlo_point(
                cells, ko, playouts, int(seeds.integers(2**31))
            )
            return PASS if point < 0 else int(point)

        return choose_action

    return make_player


def uct_player(playouts: int, exploration: float = 1.0) -> PlayerFactory:
    """Make the factory of players that search a tree of random games.

    Like ``monte_carlo_player``, but the random games are not spread evenly:
    a tree of moves (UCT) sends more of them to the promising moves, and
    looks several moves ahead. The player is stronger when ``playouts`` is
    larger, and a move takes proportionally longer.

    Parameters
    ----------
    playouts : int
        Number of random games per move.
    exploration : float
        Weight of the exploration term of UCB1; larger tries more moves.

    Returns
    -------
    callable
        ``factory(seed)`` gives a player like the one of ``random_player``.
    """
    def make_player(seed):
        seeds = np.random.default_rng(seed)

        def choose_action(board):
            cells, ko = _to_kernel_board(board)
            point = _uct_point(
                cells, ko, playouts, exploration, int(seeds.integers(2**31))
            )
            return PASS if point < 0 else int(point)

        return choose_action

    return make_player


def make_ladder(
    playouts: tuple[int, ...] = DEFAULT_PLAYOUTS,
) -> dict[str, PlayerFactory]:
    """Reference players, from the weakest to the strongest.

    Parameters
    ----------
    playouts : tuple of int
        Random games per move of the Monte Carlo players, increasing.

    Returns
    -------
    dict
        Name of the player to its factory. The first player is the random one,
        the anchor of the ratings.
    """
    ladder = {"random": random_player, "bot": bot_player}
    for count in playouts:
        ladder[f"monte-carlo-{count}"] = monte_carlo_player(count)
    return ladder


def _play_round_robin(
    players: Mapping[str, PlayerFactory],
    games_per_pair: int,
    seed: int,
    num_workers: int,
) -> np.ndarray:
    """Result table ``wins[i][j]``: games of player ``i`` won against ``j``.

    Every pair plays ``games_per_pair`` games, half of them with each color.
    """
    factories = list(players.values())
    tasks = []
    for pair_index, (i, j) in enumerate(
        itertools.combinations(range(len(factories)), 2)
    ):
        for game in range(games_per_pair):
            black, white = (i, j) if game % 2 == 0 else (j, i)
            game_seed = (seed * 1000 + pair_index) * games_per_pair + game
            tasks.append((black, white, game_seed))

    def play(task):
        black, white, game_seed = task
        black_won = go_env.play_match(
            factories[black](2 * game_seed),
            factories[white](2 * game_seed + 1),
            seed=game_seed,
        )
        return (black, white) if black_won else (white, black)

    wins = np.zeros((len(factories), len(factories)), dtype=int)
    with concurrent.futures.ThreadPoolExecutor(num_workers) as pool:
        for winner, loser in pool.map(play, tasks):
            wins[winner, loser] += 1
    return wins


def estimate_elo(
    agent: Callable[[np.ndarray], int],
    ladder: Mapping[str, PlayerFactory] | None = None,
    games_per_pair: int = 100,
    seed: int = 0,
    num_workers: int | None = None,
    num_bootstrap: int = 100,
) -> dict:
    """Elo rating of ``agent`` on a ladder of reference players.

    The agent and the ladder play a round robin. All ratings are fitted
    together, with the first player of the ladder (random) fixed to 0. The
    interval comes from a bootstrap: the results of every pair are drawn again
    from their observed win rate, and the ratings are fitted again.

    Parameters
    ----------
    agent : callable
        Maps a board of shape ``(9, 9)`` (the point of view of the player to
        move, as in ``go_env.play_match``) to an action. It must be safe to
        call from several threads, as a network in evaluation mode is.
    ladder : mapping, optional
        Name to player factory, the weakest first. Default: ``make_ladder()``.
    games_per_pair : int
        Games of every pair of players, half of them with each color.
    seed : int
        Seed of the openings and of the moves of the ladder players.
    num_workers : int, optional
        Games played at the same time. Default: the number of CPU cores.
    num_bootstrap : int
        Number of bootstrap draws for the interval.

    Returns
    -------
    dict
        ``names`` (the ladder, then ``"agent"``), ``elo`` (rating of every
        player), ``low`` and ``high`` (95% interval of every rating) and
        ``wins`` (the result table ``wins[i][j]``).
    """
    ladder = make_ladder() if ladder is None else ladder
    players = {**ladder, "agent": lambda game_seed: agent}
    wins = _play_round_robin(
        players,
        games_per_pair=games_per_pair,
        seed=seed,
        num_workers=num_workers or os.cpu_count(),
    )
    elo = go_env.fit_elo(wins, anchor=0)

    random = np.random.default_rng(seed)
    games = wins + wins.T
    rates = wins / np.maximum(games, 1)
    draws = []
    for _ in range(num_bootstrap):
        # Draw the wins of every pair (i < j) again; the rest are its losses.
        upper = np.triu(random.binomial(games, rates), k=1)
        draw = upper + np.tril(games - upper.T, k=-1)
        draws.append(go_env.fit_elo(draw, anchor=0))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        "names": list(players),
        "elo": elo,
        "low": low,
        "high": high,
        "wins": wins,
    }
