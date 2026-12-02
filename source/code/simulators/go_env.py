"""Go on a 9x9 board used by the imitation learning homework.

The rules are the usual ones: stones without liberties are captured, suicide
and immediate recapture in a ko are not allowed, and the game ends when both
players pass in a row (or after ``MAX_MOVES`` moves). The winner is decided by
area scoring: stones plus the empty regions that touch one color only, with a
komi of 6.5 for white.

The agent always sees the board from its own point of view: its stones are
``OWN``, the stones of the opponent are ``OPPONENT``. The opponent is a random
player that never fills its own eyes. The rules are compiled with ``numba``,
because they run on every move.

``estimate_rank`` measures the strength of an agent in Elo and in kyu / dan
with games against the Go engine Pachi (``pachi``, from the package
``pachi-numba``), played in parallel threads.
Pachi was placed on the kyu / dan scale once, with games against KataGo
playing like a human (``go/calibrate_pachi.py``), so the answer is a rough
estimate.
"""

import math
import os
import pathlib
import re
from collections.abc import Callable, Sequence

import numpy as np
import pachi_numba
from numba import njit
from pachi_numba.parallel import map_games

from ..progress import ProgressBar
from ..rollouts import show_rollouts  # noqa: F401  (re-exported for the notebooks)
from ..torch_threads import single_thread
from . import pachi

BOARD_SIZE = 9
NUM_POINTS = BOARD_SIZE * BOARD_SIZE
PASS = NUM_POINTS
NUM_ACTIONS = NUM_POINTS + 1
MAX_MOVES = 200
OPENING_MOVES = 4  # random moves at the start of a match between two players
KOMI = 6.5

# Values of a point in an observation of shape (9, 9).
EMPTY = 0
OWN = 1
OPPONENT = 2
KO = 3  # empty, but the player to move may not play here (ko)
NUM_BOARD_CLASSES = 4


class GoBoard(np.ndarray):
    """A board with the agent's signed komi and capture difference attached."""

    def __array_finalize__(self, source):
        self.komi = getattr(source, "komi", 0.0)
        self.capture_difference = getattr(source, "capture_difference", 0)


def _agent_observation(board, agent_is_black, captured_by_agent=0,
                       captured_by_opponent=0):
    """Return a board with features from the agent's point of view."""
    observation = np.asarray(board).copy().view(GoBoard)
    observation.komi = -KOMI if agent_is_black else KOMI
    observation.capture_difference = captured_by_agent - captured_by_opponent
    return observation


def _neighbor_table():
    table = []
    for point in range(NUM_POINTS):
        row, column = divmod(point, BOARD_SIZE)
        neighbors = []
        for d_row, d_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            next_row, next_column = row + d_row, column + d_column
            if 0 <= next_row < BOARD_SIZE and 0 <= next_column < BOARD_SIZE:
                neighbors.append(next_row * BOARD_SIZE + next_column)
        table.append(tuple(neighbors))
    return tuple(table)


NEIGHBORS = _neighbor_table()


def _neighbor_array():
    table = np.full((NUM_POINTS, 4), -1, dtype=np.int64)
    for point, neighbors in enumerate(NEIGHBORS):
        table[point, :len(neighbors)] = neighbors
    return table


# The rules run on every move of every game, so they are compiled with
# ``numba``. The compiled functions take a flat board of ``NUM_POINTS`` values
# without ``KO`` marks, and the ko point (or -1) apart; see
# ``_to_kernel_board``. ``go_ladder`` uses them for its random games.
_NEIGHBORS = _neighbor_array()


@njit(cache=True, nogil=True)
def _group(board, start, members, seen):
    """Size and number of liberties of the group at ``start``.

    The stones of the group are left in ``members[:size]``.
    """
    color = board[start]
    seen[:] = False
    seen[start] = True
    members[0] = start
    size = 1
    head = 0
    liberties = 0
    while head < size:
        point = members[head]
        head += 1
        for k in range(4):
            neighbor = _NEIGHBORS[point, k]
            if neighbor < 0 or seen[neighbor]:
                continue
            if board[neighbor] == EMPTY:
                seen[neighbor] = True
                liberties += 1
            elif board[neighbor] == color:
                seen[neighbor] = True
                members[size] = neighbor
                size += 1
    return size, liberties


@njit(cache=True, nogil=True)
def _play(board, point, color, members, seen):
    """Play ``point`` for ``color`` on ``board`` (changed in place).

    Returns ``(is_legal, ko_point, captured)``; ``ko_point`` is -1 if there is
    no ko. An illegal move leaves ``board`` as it was. The ko of the previous
    move is not checked here.
    """
    if board[point] != EMPTY:
        return False, -1, 0
    board[point] = color
    other = OWN + OPPONENT - color
    captured = 0
    captured_point = -1
    for k in range(4):
        neighbor = _NEIGHBORS[point, k]
        if neighbor < 0 or board[neighbor] != other:
            continue
        size, liberties = _group(board, neighbor, members, seen)
        if liberties == 0:
            for i in range(size):
                board[members[i]] = EMPTY
            captured += size
            captured_point = neighbor
    size, liberties = _group(board, point, members, seen)
    if liberties == 0:
        board[point] = EMPTY  # suicide
        return False, -1, 0
    if captured == 1 and size == 1 and liberties == 1:
        return True, captured_point, captured
    return True, -1, captured


@njit(cache=True, nogil=True)
def _is_own_eye(board, point, color):
    for k in range(4):
        neighbor = _NEIGHBORS[point, k]
        if neighbor >= 0 and board[neighbor] != color:
            return False
    return True


@njit(cache=True, nogil=True)
def _area_score(board):
    """Area of ``OWN`` minus area of ``OPPONENT``."""
    score = 0
    visited = np.zeros(NUM_POINTS, np.bool_)
    queue = np.empty(NUM_POINTS, np.int64)
    for start in range(NUM_POINTS):
        if board[start] == OWN:
            score += 1
        elif board[start] == OPPONENT:
            score -= 1
        elif not visited[start]:
            visited[start] = True
            queue[0] = start
            size = 1
            head = 0
            touches_own = False
            touches_opponent = False
            while head < size:
                point = queue[head]
                head += 1
                for k in range(4):
                    neighbor = _NEIGHBORS[point, k]
                    if neighbor < 0:
                        continue
                    if board[neighbor] == EMPTY:
                        if not visited[neighbor]:
                            visited[neighbor] = True
                            queue[size] = neighbor
                            size += 1
                    elif board[neighbor] == OWN:
                        touches_own = True
                    else:
                        touches_opponent = True
            if touches_own and not touches_opponent:
                score += size
            elif touches_opponent and not touches_own:
                score -= size
    return score


@njit(cache=True, nogil=True)
def _play_own(board, point, ko):
    """``_play`` for ``OWN`` that also forbids the ko point."""
    if point == ko:
        return False, -1, 0
    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    return _play(board, point, OWN, members, seen)


@njit(cache=True, nogil=True)
def _legal_points(board, ko):
    """Whether every point is a legal move for ``OWN``, shape ``(81,)``."""
    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    trial = np.empty_like(board)
    legal = np.zeros(NUM_POINTS, np.bool_)
    for point in range(NUM_POINTS):
        if board[point] != EMPTY or point == ko:
            continue
        trial[:] = board
        legal[point] = _play(trial, point, OWN, members, seen)[0]
    return legal


@njit(cache=True, nogil=True)
def _bot_candidates(board, ko):
    """Points the built-in opponent chooses from, in increasing order.

    These are the legal points that do not fill an own eye; if some of them
    capture stones, only those that capture the most.
    """
    members = np.empty(NUM_POINTS, np.int64)
    seen = np.zeros(NUM_POINTS, np.bool_)
    trial = np.empty_like(board)
    candidates = np.empty(NUM_POINTS, np.int64)
    captures = np.empty(NUM_POINTS, np.int64)
    count = 0
    most_captures = 0
    for point in range(NUM_POINTS):
        if board[point] != EMPTY or point == ko:
            continue
        if _is_own_eye(board, point, OWN):
            continue
        trial[:] = board
        is_legal, _, captured = _play(trial, point, OWN, members, seen)
        if is_legal:
            candidates[count] = point
            captures[count] = captured
            count += 1
            most_captures = max(most_captures, captured)
    return candidates[:count][captures[:count] == most_captures]


def _to_kernel_board(board):
    """Flat ``int8`` board without ``KO`` marks, and the ko point (or -1)."""
    cells = np.asarray(board, dtype=np.int8).reshape(-1).copy()
    ko_points = np.flatnonzero(cells == KO)
    cells[ko_points] = EMPTY
    return cells, int(ko_points[0]) if len(ko_points) else -1


def play_move(board, action):
    """Play ``action`` for the player to move.

    Parameters
    ----------
    board : numpy.ndarray
        Observation of shape ``(9, 9)`` from the point of view of the player to
        move.
    action : int
        A point ``0 .. 80`` (row-major) or ``PASS``.

    Returns
    -------
    tuple or None
        ``(next_board, captured)`` where ``next_board`` is the position from the
        point of view of the other player, or ``None`` if the move is illegal.

    Raises
    ------
    ValueError
        If ``action`` is not a point or ``PASS``.
    """
    if not 0 <= action <= PASS:
        raise ValueError(f"An action is 0 .. {PASS}, got {action}.")
    cells, ko = _to_kernel_board(board)
    captured = 0
    if action == PASS:
        ko = -1
    else:
        is_legal, ko, captured = _play_own(cells, action, ko)
        if not is_legal:
            return None
    next_board = np.full(NUM_POINTS, EMPTY, dtype=np.uint8)
    next_board[cells == OWN] = OPPONENT
    next_board[cells == OPPONENT] = OWN
    if ko >= 0:
        next_board[ko] = KO
    return next_board.reshape(BOARD_SIZE, BOARD_SIZE), int(captured)


def is_own_eye(cells, point):
    """Whether ``point`` is an empty point surrounded by own stones only."""
    return cells[point] == EMPTY and all(
        cells[neighbor] == OWN for neighbor in NEIGHBORS[point]
    )


def legal_mask(board):
    """Boolean array of shape ``(NUM_ACTIONS,)``: which actions are legal.

    Passing is always legal.
    """
    cells, ko = _to_kernel_board(board)
    mask = np.ones(NUM_ACTIONS, dtype=bool)
    mask[:PASS] = _legal_points(cells, ko)
    return mask


def area_score(board):
    """Own area minus opponent area, for a board from the owner's view."""
    cells, _ = _to_kernel_board(board)
    return int(_area_score(cells))


def opponent_action(board, random):
    """Move of the built-in opponent for a board from its own point of view.

    It plays a random legal move that does not fill its own eye, and prefers
    the moves that capture the most stones. It passes if it has no such move.
    ``random`` is a ``numpy.random.Generator``.
    """
    cells, ko = _to_kernel_board(board)
    candidates = _bot_candidates(cells, ko)
    return int(random.choice(candidates)) if len(candidates) else PASS


class GoEnv:
    """One game against the built-in bot or a supplied opponent.

    ``reset(seed=...)`` decides the colors (the agent is black on even seeds,
    white on odd seeds). An opponent callable receives its own board view,
    including signed komi and capture difference, and returns an action.
    Stateful opponents may also implement ``reset(seed)`` and
    ``observe_agent_move(action)`` to keep their game board synchronized.
    """

    def __init__(self, opponent=None):
        self.board = None
        self._opponent = opponent
        self.agent_is_black = True
        self._random = None
        self._passes = 0
        self._moves = 0
        self.captured_by_agent = 0
        self.captured_by_opponent = 0

    def reset(self, seed):
        """Start a game and return the board from the agent's point of view."""
        self._random = np.random.default_rng(seed)
        self.agent_is_black = int(seed) % 2 == 0
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        self._passes = 0
        self._moves = 0
        self.captured_by_agent = 0
        self.captured_by_opponent = 0
        if self._opponent is not None and hasattr(self._opponent, 'reset'):
            self._opponent.reset(seed)
        if not self.agent_is_black:
            self._opponent_move()
        return _agent_observation(self.board, self.agent_is_black,
                                  self.captured_by_agent, self.captured_by_opponent)

    def step(self, action):
        """Play ``action`` (an illegal one counts as a pass).

        Returns ``(board, done)``; the board is from the agent's point of view.
        """
        played_action = self._apply(action, by_agent=True)
        if self._opponent is not None and hasattr(self._opponent, 'observe_agent_move'):
            self._opponent.observe_agent_move(played_action)
        if not self._finished():
            self._opponent_move()
        return _agent_observation(self.board, self.agent_is_black,
                                  self.captured_by_agent, self.captured_by_opponent), self._finished()

    def agent_margin(self):
        """Area of the agent minus area of the opponent, komi included."""
        score = area_score(self.board)
        # The board is now from the point of view of the player to move; the
        # agent is that player if the number of moves played is even for black.
        agent_to_move = (self._moves % 2 == 0) == self.agent_is_black
        agent_score = score if agent_to_move else -score
        komi_for_agent = -KOMI if self.agent_is_black else KOMI
        return agent_score + komi_for_agent

    def agent_won(self):
        """Whether the agent wins the finished game by area score."""
        return self.agent_margin() > 0

    def render(self, cell_size=24):
        """RGB picture of the board, for videos.

        Black and white stones are drawn in their real colors, so the picture
        does not depend on whose turn it is.
        """
        agent_to_move = (self._moves % 2 == 0) == self.agent_is_black
        black_to_move = agent_to_move == self.agent_is_black
        return render_board(self.board, black_to_move, cell_size)

    def _finished(self):
        return self._passes >= 2 or self._moves >= MAX_MOVES

    def _apply(self, action, by_agent):
        result = play_move(self.board, int(action))
        if result is None:
            result = play_move(self.board, PASS)
            action = PASS
        self.board, captured = result
        if by_agent:
            self.captured_by_agent += captured
        else:
            self.captured_by_opponent += captured
        self._passes = self._passes + 1 if action == PASS else 0
        self._moves += 1
        return action

    def _opponent_move(self):
        if self._opponent is None:
            action = opponent_action(self.board, self._random)
        else:
            observation = _agent_observation(
                self.board, not self.agent_is_black,
                self.captured_by_opponent, self.captured_by_agent)
            action = self._opponent(observation)
        self._apply(action, by_agent=False)


def render_board(board, black_to_move, cell_size=24):
    """RGB picture of a board seen by the player to move, with real colors.

    Parameters
    ----------
    board : numpy.ndarray
        Board of shape ``(9, 9)`` from the point of view of the player to move.
    black_to_move : bool
        Whether that player is black: its stones (``OWN``) are drawn black.
    cell_size : int
        Pixels per point.

    Returns
    -------
    numpy.ndarray
        Picture of shape ``(9 * cell_size, 9 * cell_size, 3)``, uint8.
    """
    black_value = OWN if black_to_move else OPPONENT
    size = cell_size * BOARD_SIZE
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = (222, 184, 110)
    center = cell_size // 2
    for index in range(BOARD_SIZE):
        line = index * cell_size + center
        image[line, center:size - center] = (60, 40, 20)
        image[center:size - center, line] = (60, 40, 20)
    rows, columns = np.mgrid[0:size, 0:size]
    for point in range(NUM_POINTS):
        value = board.reshape(-1)[point]
        if value not in (OWN, OPPONENT):
            continue
        row, column = divmod(point, BOARD_SIZE)
        distance = np.hypot(
            rows - (row * cell_size + center), columns - (column * cell_size + center)
        )
        is_black = value == black_value
        image[distance <= cell_size * 0.42] = (20, 20, 20) if is_black else (245, 245, 245)
    return image


def run_game(env, choose_action, seed, record_frames=False):
    """Play one game and return ``(agent_won, frames)``.

    ``choose_action`` maps a board of shape ``(9, 9)`` to an action. ``frames``
    holds a picture after every move pair when ``record_frames`` is set and is
    empty otherwise.
    """
    board = env.reset(seed)
    frames = [env.render()] if record_frames else []
    done = env._finished()
    while not done:
        board, done = env.step(choose_action(board))
        if record_frames:
            frames.append(env.render())
    return env.agent_won(), frames


@single_thread()  # one action at a time: see torch_threads.single_thread
def win_rate(choose_action, seeds, show_progress=True):
    """Fraction of games, one per seed, that the agent wins.

    With ``show_progress`` a progress bar shows the games played, the time
    left and the win rate so far.
    """
    env = GoEnv()
    seeds = list(seeds)
    bar = ProgressBar(len(seeds), "test games", enabled=show_progress)
    wins = []
    for seed in seeds:
        wins.append(run_game(env, choose_action, seed)[0])
        bar.update(win_rate=f"{np.mean(wins):.0%}")
    return float(np.mean(wins))


@single_thread()  # one action at a time: see torch_threads.single_thread
def record_games_against_bot(choose_action, num_games=5, seed=0, candidates=None):
    """Recorded games of the agent against the bot of ``GoEnv``, for ``show_rollouts``.

    Game ``i`` is ``run_game`` with the seed ``seed + i``: the agent is black
    when that seed is even. With ``candidates``, that many games are played
    and the ``num_games`` with the largest score margin of the agent are
    returned, the best first.

    Returns
    -------
    list of tuple
        ``(title, frames)``, one per game; the title holds the result and the
        margin (``'bot, agent black: won by 12.5'``), the frames show the
        board after every move pair.

    Examples
    --------
    >>> show_rollouts(record_games_against_bot(agent, num_games=5), num_columns=5)
    """
    env = GoEnv()
    games = []
    for game_seed in range(seed, seed + (candidates or num_games)):
        _, frames = run_game(env, choose_action, game_seed, record_frames=True)
        color = "black" if env.agent_is_black else "white"
        margin = env.agent_margin()
        games.append((margin, f"bot, agent {color}: {_result_text(margin)}", frames))
    return _best_games(games, num_games, candidates)


def play_match(choose_black, choose_white, seed):
    """Play one game between two players and return whether black wins.

    Both players map a board of shape ``(9, 9)`` (from their own point of view)
    to an action. The first ``OPENING_MOVES`` moves are random and decided by
    ``seed``, so that two players that always make the same move still play
    different games. The winner is decided by area scoring with komi.
    """
    random = np.random.default_rng(seed)
    players = (choose_black, choose_white)
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    moves, passes = 0, 0
    captured_by_black, captured_by_white = 0, 0
    while passes < 2 and moves < MAX_MOVES:
        if moves < OPENING_MOVES:
            legal = np.flatnonzero(legal_mask(board)[:PASS])
            action = int(random.choice(legal)) if len(legal) else PASS
        else:
            black_to_move = moves % 2 == 0
            observation = _agent_observation(
                board, black_to_move,
                captured_by_black if black_to_move else captured_by_white,
                captured_by_white if black_to_move else captured_by_black,
            )
            action = int(players[moves % 2](observation))
        result = play_move(board, action)
        if result is None:
            action, result = PASS, play_move(board, PASS)
        if moves % 2 == 0:
            captured_by_black += result[1]
        else:
            captured_by_white += result[1]
        board = result[0]
        passes = passes + 1 if action == PASS else 0
        moves += 1
    black_to_move = moves % 2 == 0
    black_score = area_score(board) * (1 if black_to_move else -1)
    return black_score - KOMI > 0


def fit_elo(wins, anchor=0, prior_wins=0.5):
    """Elo ratings from a table of results (Bradley-Terry model).

    Parameters
    ----------
    wins : array-like, shape (n, n)
        ``wins[i][j]`` is the number of games player ``i`` won against ``j``.
    anchor : int
        Index of the player whose rating is fixed to 0.
    prior_wins : float
        Fake wins added for every ordered pair of players. They keep a rating
        finite when a player has won (or lost) all of its games.

    Returns
    -------
    numpy.ndarray, shape (n,)
        Ratings. A difference of 400 means that the stronger player wins 10
        games out of 11.
    """
    wins = np.asarray(wins, dtype=float)
    size = len(wins)
    wins = wins + prior_wins * (1 - np.eye(size))
    games = wins + wins.T
    strength = np.ones(size)
    for _ in range(1000):
        expected = (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        strength = wins.sum(axis=1) / expected
        strength = strength / strength[anchor]
    return 400 * np.log10(strength)


# The reference players of ``estimate_rank`` are Pachi with a given number of
# random games per move, and their Elo. The Elo scale and the kyu / dan scale
# come from games of Pachi against KataGo playing like a human of 20k, 10k
# and 5k (``go/calibrate_pachi.py``; KataGo 20 kyu has Elo 0). On 9x9 a rank
# is worth only about 22 Elo, and with 12 games per pair the ranks are rough:
# about 3 stones either way.
PACHI_ELO = {500: 231.0, 2000: 289.0, 8000: 372.0}
ELO_PER_STONE = 21.7  # difference of Elo between two neighbor ranks
ELO_OF_1_KYU = 413.5


def rank_to_strength(rank: str) -> float:
    """Convert ``"6k"`` or ``"2d"`` into stones: 1 kyu is 0, 1 dan is 1."""
    match = re.fullmatch(r"(\d+)([kd])", rank.strip().lower())
    if match is None:
        raise ValueError(f"A rank looks like '6k' or '2d', got '{rank}'.")
    number = int(match.group(1))
    return float(1 - number if match.group(2) == "k" else number)


def strength_to_rank(strength: float) -> str:
    """Convert stones (see ``rank_to_strength``) into text like ``5.3 kyu``."""
    if strength >= 1:
        return f"{strength:.1f} dan"
    if strength <= 0:
        return f"{1 - strength:.1f} kyu"
    return "between 1 kyu and 1 dan"


def elo_to_strength(elo: float) -> float:
    """Convert Elo (scale of ``PACHI_ELO``) into stones, 1 kyu is 0."""
    return (elo - ELO_OF_1_KYU) / ELO_PER_STONE


def play_against_pachi(
    choose_action: Callable[[np.ndarray], int],
    playouts: int,
    agent_is_black: bool,
    seed: int,
) -> bool:
    """Play one game between the agent and Pachi; return if the agent wins.

    The first ``OPENING_MOVES`` moves are random and decided by ``seed``, so
    that deterministic players do not repeat the same game. The winner is
    decided by area scoring with komi ``KOMI`` after Pachi removed the dead
    stones (unlike the plain ``area_score``). A resignation of Pachi is a win
    of the agent.

    Parameters
    ----------
    choose_action : callable
        Maps a board of shape ``(9, 9)``, from the point of view of the agent,
        to an action ``0 .. 80`` or ``PASS``. An illegal move is a pass.
    playouts : int
        Random games per move of Pachi, at least 500; more is stronger.
    agent_is_black : bool
        Whether the agent moves first.
    seed : int
        Seed of the random opening moves and of Pachi.

    Returns
    -------
    bool
        Whether the agent wins.
    """
    return _play_against_pachi(choose_action, playouts, agent_is_black, seed, False)[0]


def _result_text(margin):
    """``'won by 12.5'``, ``'lost by 3.5'`` or ``'won (resigned)'`` for an agent's margin."""
    if margin == float("inf"):
        return "won (resigned)"
    return f"{'won' if margin > 0 else 'lost'} by {abs(margin):.1f}"


def _best_games(games, num_games, candidates):
    """The ``num_games`` of ``(margin, title, frames)`` with the largest margin, best first.

    Without ``candidates`` all games are returned in their order.
    """
    if candidates is not None:
        games = sorted(games, key=lambda game: -game[0])[:num_games]
    return [(title, frames) for _, title, frames in games]


@single_thread()  # one action at a time: see torch_threads.single_thread
def pachi_win_rate(
    choose_action: Callable[[np.ndarray], int],
    seeds: Sequence[int],
    playouts: int = 500,
    max_workers: int | None = None,
    show_progress: bool = True,
) -> float:
    """Fraction of games against Pachi, one per seed, that the agent wins.

    Every game is ``play_against_pachi`` with ``seed``; the agent is black on
    even seeds and white on odd seeds, as in ``GoEnv``. The games run in
    parallel threads, so ``choose_action`` must be safe to call from several
    threads at once (see ``estimate_rank``).

    Parameters
    ----------
    choose_action : callable
        Maps a board of shape ``(9, 9)`` to an action.
    seeds : sequence of int
        One game per seed.
    playouts : int
        Random games per move of Pachi (500: about 9 kyu).
    max_workers : int, optional
        Games played at once; by default the number of CPUs.
    show_progress : bool
        Show a progress bar of the games, the time left and the win rate so far.

    Returns
    -------
    float
        Win rate between 0 and 1.
    """
    seeds = [int(seed) for seed in seeds]
    bar = ProgressBar(len(seeds), f"test games against Pachi {playouts}", enabled=show_progress)
    won_so_far = []

    def play(seed):
        agent_won = play_against_pachi(
            choose_action, playouts=playouts, agent_is_black=seed % 2 == 0, seed=seed)
        won_so_far.append(agent_won)
        bar.update(win_rate=f"{np.mean(won_so_far):.0%}")
        return agent_won

    return float(np.mean(map_games(play, seeds, max_workers=max_workers)))


def record_against_pachi(
    choose_action: Callable[[np.ndarray], int],
    playouts: int,
    agent_is_black: bool,
    seed: int,
) -> tuple:
    """Play one game like ``play_against_pachi`` and record it for a video.

    Returns
    -------
    tuple
        ``(agent_won, frames)``: whether the agent wins, and an RGB picture
        of the board at the start and after every move (``render_board``).
    """
    agent_won, _, frames = _play_against_pachi(choose_action, playouts, agent_is_black, seed, True)
    return agent_won, frames


def _play_against_pachi(choose_action, playouts, agent_is_black, seed, record_frames):
    """The game of ``play_against_pachi``; returns ``(agent_won, agent_margin, frames)``.

    ``agent_margin`` is the area of the agent minus Pachi's, komi included;
    ``inf`` when Pachi resigned.
    """
    player = pachi.PachiPlayer(
        size=BOARD_SIZE, komi=KOMI, playouts=playouts, seed=seed
    )
    random = np.random.default_rng(seed)
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    frames = [render_board(board, black_to_move=True)] if record_frames else []
    moves, passes = 0, 0
    captured_by_agent, captured_by_opponent = 0, 0
    while passes < 2 and moves < MAX_MOVES:
        agent_moves = (moves % 2 == 0) == agent_is_black
        if moves < OPENING_MOVES:
            legal = np.flatnonzero(legal_mask(board)[:PASS])
            action = int(random.choice(legal)) if len(legal) else PASS
            player.play(pachi.PASS if action == PASS else action)
        elif agent_moves:
            action = int(choose_action(_agent_observation(
                board, agent_is_black, captured_by_agent, captured_by_opponent
            )))
            if play_move(board, action) is None:
                action = PASS
            player.play(pachi.PASS if action == PASS else action)
        else:
            point = player.genmove()
            if point == pachi.RESIGN:
                return True, float("inf"), frames
            action = PASS if point == pachi.PASS else point
            if play_move(board, action) is None:
                raise RuntimeError(f"Pachi played an illegal move {point}.")
        board, captured = play_move(board, action)
        if agent_moves:
            captured_by_agent += captured
        else:
            captured_by_opponent += captured
        passes = passes + 1 if action == PASS else 0
        moves += 1
        if record_frames:
            frames.append(render_board(board, black_to_move=moves % 2 == 0))

    black_margin = float(player.black_margin())
    agent_margin = black_margin if agent_is_black else -black_margin
    return agent_margin > 0, agent_margin, frames


@single_thread()  # one action at a time: see torch_threads.single_thread
def record_games_against_pachi(
    choose_action: Callable[[np.ndarray], int],
    playouts: Sequence[int] = tuple(PACHI_ELO),
    num_games: int = 5,
    seed: int = 0,
    max_workers: int | None = None,
    show_progress: bool = True,
    candidates: int | None = None,
) -> list:
    """Recorded games of the agent against Pachi, for ``show_rollouts``.

    For every number of ``playouts`` the agent plays ``num_games`` games, as
    in ``estimate_rank``: game ``i`` uses ``seed + i``, the agent is black in
    the even games. The games run in parallel threads. With ``candidates``,
    ``candidates`` games are played for every number of ``playouts`` and the
    ``num_games`` with the largest score margin of the agent are kept, the
    best first.

    Returns
    -------
    list of tuple
        ``(title, frames)``, ordered by ``playouts`` and then by game (or by
        margin, with ``candidates``), so that
        ``show_rollouts(..., num_columns=num_games)`` shows one row per
        strength of Pachi. The title holds the result and the margin
        (``'Pachi 500, agent white: lost by 30.5'``).

    Examples
    --------
    >>> recordings = record_games_against_pachi(agent, num_games=5)
    >>> show_rollouts(recordings, num_columns=5)
    """
    played = candidates or num_games
    tasks = [(count, game) for count in playouts for game in range(played)]
    bar = ProgressBar(len(tasks), "recorded games against Pachi", enabled=show_progress)

    def play(task):
        count, game = task
        _, margin, frames = _play_against_pachi(
            choose_action, count, agent_is_black=game % 2 == 0, seed=seed + game, record_frames=True)
        bar.update()
        color = "black" if game % 2 == 0 else "white"
        return margin, f"Pachi {count}, agent {color}: {_result_text(margin)}", frames

    games = map_games(play, tasks, max_workers=max_workers)
    recordings = []
    for start in range(0, len(games), played):
        recordings += _best_games(games[start:start + played], num_games, candidates)
    return recordings


@single_thread()  # one action at a time: see torch_threads.single_thread
def estimate_rank(
    choose_action: Callable[[np.ndarray], int],
    playouts: Sequence[int] = tuple(PACHI_ELO),
    num_games: int = 10,
    seed: int = 0,
    max_workers: int | None = None,
    show_progress: bool = True,
) -> dict:
    """Estimate the Elo and the kyu / dan rank of an agent against Pachi.

    For every number of ``playouts`` the agent plays ``num_games`` games
    against Pachi, half as black and half as white. The Elo of the agent is
    the value for which the expected number of wins equals the real number,
    when the chance to win against an opponent with Elo ``e`` is
    ``1 / (1 + 10 ** ((e - elo) / 400))``. Half a win and half a loss against
    every opponent are added, so that the answer stays finite. If the agent
    wins all games or none, the answer is only a bound (``"is_bound"``).
    The games run in parallel threads, so ``choose_action`` must be safe to
    call from several threads at once (a network in ``eval`` mode under
    ``torch.no_grad`` is). A game takes a few seconds against 500 or 2000
    playouts and about 10 s against 8000; the first use compiles Pachi
    (about a minute and a half).

    Parameters
    ----------
    choose_action : callable
        Maps a board of shape ``(9, 9)`` to an action; see
        ``play_against_pachi``.
    playouts : sequence of int
        Strengths of the opponents, keys of ``PACHI_ELO``.
    num_games : int
        Games per opponent.
    seed : int
        Seed of the first game; game ``i`` uses ``seed + i``.
    max_workers : int, optional
        Games played at once; by default the number of CPUs, 1 plays them
        one after another.
    show_progress : bool
        Show a progress bar of the games, the time left and the wins so far.

    Returns
    -------
    dict
        ``"elo"`` and ``"elo_standard_error"``: on the scale of
        ``PACHI_ELO`` (KataGo 20 kyu is 0); ``"rank"``: text such as
        ``"8.2 kyu"``; ``"strength"`` and ``"standard_error"``: in stones,
        1 kyu is 0 and 1 dan is 1; ``"is_bound"``: whether the agent won all
        games or none; ``"wins"``: playouts -> number of won games.

    Examples
    --------
    >>> result = estimate_rank(agent, num_games=10)
    >>> print(f"{result['elo']:.0f} Elo, {result['rank']}")
    150 Elo, 13.1 kyu
    """
    unknown = set(playouts) - set(PACHI_ELO)
    if unknown:
        raise ValueError(f"No calibrated Elo for playouts {sorted(unknown)}.")
    tasks = [(count, game) for count in playouts for game in range(num_games)]
    bar = ProgressBar(len(tasks), "games against Pachi", enabled=show_progress)
    won_so_far = []

    def play(task):
        agent_won = play_against_pachi(
            choose_action,
            playouts=task[0],
            agent_is_black=task[1] % 2 == 0,
            seed=seed + task[1],
        )
        won_so_far.append(agent_won)
        bar.update(wins=f"{sum(won_so_far)}/{len(won_so_far)}")
        return agent_won

    results = map_games(play, tasks, max_workers=max_workers)
    wins = {count: 0 for count in playouts}
    for (count, _), agent_won in zip(tasks, results):
        wins[count] += agent_won

    opponents = np.array([PACHI_ELO[count] for count in playouts])
    won = np.array([wins[count] for count in playouts]) + 0.5
    games = num_games + 1.0

    def win_chance(elo):
        return 1 / (1 + 10 ** ((opponents - elo) / 400))

    low, high = -3000.0, 4000.0
    for _ in range(60):  # expected wins grow with Elo: bisection
        middle = (low + high) / 2
        if (games * win_chance(middle)).sum() < won.sum():
            low = middle
        else:
            high = middle
    elo = (low + high) / 2
    chance = win_chance(elo)
    slope = math.log(10) / 400
    information = (games * chance * (1 - chance)).sum() * slope**2
    elo_error = float(information**-0.5)
    total_wins = sum(wins.values())
    return {
        "elo": elo,
        "elo_standard_error": elo_error,
        "rank": strength_to_rank(elo_to_strength(elo)),
        "strength": elo_to_strength(elo),
        "standard_error": elo_error / ELO_PER_STONE,
        "is_bound": total_wins in (0, num_games * len(playouts)),
        "wins": wins,
    }


def play_pachi_game(playouts: int, seed: int, resign_threshold: float = 0.0) -> dict:
    """One game of Pachi against itself, recorded as demonstrations.

    The first ``OPENING_MOVES`` moves are random and decided by ``seed`` (so
    that the games differ) and are not recorded; then Pachi plays both colors
    until two passes in a row, a resignation or ``MAX_MOVES`` moves. Every
    move of Pachi is recorded with the board it saw. By default Pachi does not
    resign, so that the games are played to the end: with Pachi's usual
    threshold (0.2) a game of 1000 playouts ends after about 30 moves,
    without endgame and without passes; without it, after about 140 moves
    and two passes.

    Parameters
    ----------
    playouts : int
        Random games per move of Pachi, at least 500; more is stronger.
    seed : int
        Seed of the random opening and of Pachi.
    resign_threshold : float
        Pachi resigns below this win chance (the game ends there); 0 never.

    Returns
    -------
    dict
        ``"boards"``: uint8 array of shape ``(n, 9, 9)``, each from the point
        of view of the player to move (as ``GoEnv`` observations);
        ``"actions"``: int64 array of shape ``(n,)``, the moves of Pachi
        (``0 .. 80`` or ``PASS``).
    """
    player = pachi.PachiPlayer(size=BOARD_SIZE, komi=KOMI, playouts=playouts, seed=seed,
                               resign_threshold=resign_threshold)
    random = np.random.default_rng(seed)
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    boards, actions = [], []
    moves, passes = 0, 0
    while passes < 2 and moves < MAX_MOVES:
        if moves < OPENING_MOVES:
            legal = np.flatnonzero(legal_mask(board)[:PASS])
            action = int(random.choice(legal)) if len(legal) else PASS
            player.play(pachi.PASS if action == PASS else action)
        else:
            point = player.genmove()
            if point == pachi.RESIGN:
                break
            action = PASS if point == pachi.PASS else point
            boards.append(board)
            actions.append(action)
        next_position = play_move(board, action)
        if next_position is None:
            raise RuntimeError(f"Pachi played an illegal move {action}.")
        board = next_position[0]
        passes = passes + 1 if action == PASS else 0
        moves += 1
    return {
        "boards": np.array(boards, dtype=np.uint8).reshape(-1, BOARD_SIZE, BOARD_SIZE),
        "actions": np.array(actions, dtype=np.int64),
    }


def generate_demonstrations(
    num_games: int,
    playouts: int = 1000,
    seed: int = 0,
    resign_threshold: float = 0.0,
    max_workers: int | None = None,
    show_progress: bool = True,
) -> dict:
    """Demonstrations of an expert: games of Pachi against itself.

    Game ``i`` is ``play_pachi_game(playouts, seed + i, resign_threshold)``;
    the games run in
    parallel threads and the result does not depend on their number. The
    moves of all games are concatenated, game by game.

    Parameters
    ----------
    num_games : int
        Number of games.
    playouts : int
        Random games per move of Pachi (1000: about 8 kyu; a game of about
        140 moves takes about 4 s on one core).
    seed : int
        Seed of the first game.
    resign_threshold : float
        See ``play_pachi_game``.
    max_workers : int, optional
        Games played at once; by default the number of CPUs.
    show_progress : bool
        Show a progress bar of the games, the time left and the moves so far.

    Returns
    -------
    dict
        ``"boards"`` (uint8, ``(N, 9, 9)``) and ``"actions"`` (int64,
        ``(N,)``) as in ``play_pachi_game``, and ``"games"`` (int64,
        ``(N,)``): the game ``0 .. num_games - 1`` of every move.

    Examples
    --------
    >>> data = generate_demonstrations(num_games=2, playouts=500)
    >>> len(data["actions"]) == len(data["boards"]) == len(data["games"])
    True
    """
    bar = ProgressBar(num_games, "Pachi games", enabled=show_progress)
    moves_so_far = [0]

    def play(game):
        result = play_pachi_game(playouts, seed + game, resign_threshold)
        moves_so_far.append(len(result["actions"]))
        bar.update(moves=sum(moves_so_far))
        return result

    games = map_games(play, range(num_games), max_workers=max_workers)
    return {
        "boards": np.concatenate([game["boards"] for game in games]),
        "actions": np.concatenate([game["actions"] for game in games]),
        "games": np.concatenate(
            [np.full(len(game["actions"]), index, dtype=np.int64)
             for index, game in enumerate(games)]
        ),
    }


# Demonstrations of the imitation task: Pachi with this many random games per
# move (about 8 kyu) against itself.
DEMONSTRATION_PLAYOUTS = 1000


DEMONSTRATIONS_FILE = "rollout_data.npz"


def _demonstration_parameters(playouts: int, seed: int, resign_threshold: float) -> dict:
    """Everything the games depend on; stored with the cached games."""
    return {
        "playouts": np.int64(playouts),
        "seed": np.int64(seed),
        "resign_threshold": np.float64(resign_threshold),
        "opening_moves": np.int64(OPENING_MOVES),
        "pachi_numba_version": np.array(pachi_numba.__version__),
    }


def load_demonstrations(
    num_games: int,
    playouts: int = DEMONSTRATION_PLAYOUTS,
    seed: int = 0,
    resign_threshold: float = 0.0,
    max_workers: int | None = None,
    path: str | pathlib.Path = DEMONSTRATIONS_FILE,
    show_progress: bool = True,
) -> dict:
    """The demonstrations of ``generate_demonstrations``, cached in ``path``.

    The file keeps the games together with the parameters they were played
    with (``playouts``, ``seed``, ``resign_threshold``, ``OPENING_MOVES`` and
    the version of ``pachi-numba``). With the same parameters, a request for
    at most as many games as the file holds takes the first ones from it,
    and a request for more plays only the missing games and adds them. With
    other parameters the games are played anew and replace the file. Game
    ``i`` is always the same game, so the result is the same as
    ``generate_demonstrations``.

    Parameters
    ----------
    num_games, playouts, seed, resign_threshold, max_workers, show_progress
        As in ``generate_demonstrations`` (the progress bar is shown only
        when games are played).
    path : str or pathlib.Path
        The cache file; by default ``rollout_data.npz`` in the working
        directory.

    Returns
    -------
    dict
        ``"boards"``, ``"actions"`` and ``"games"`` as in
        ``generate_demonstrations``.

    Examples
    --------
    >>> data = load_demonstrations(num_games=1000)  # minutes the first time
    >>> data = load_demonstrations(num_games=16)  # the first 16, from the file
    """
    path = pathlib.Path(path)
    parameters = _demonstration_parameters(playouts, seed, resign_threshold)
    cached = None
    if path.is_file():
        with np.load(path) as file:
            same_parameters = all(
                key in file.files and file[key] == value for key, value in parameters.items()
            )
            if same_parameters:
                cached = {key: file[key] for key in ("boards", "actions", "games")}
    cached_games = int(cached["games"].max()) + 1 if cached and len(cached["games"]) else 0

    if cached_games < num_games:
        missing = generate_demonstrations(
            num_games - cached_games,
            playouts=playouts,
            seed=seed + cached_games,
            resign_threshold=resign_threshold,
            max_workers=max_workers,
            show_progress=show_progress,
        )
        missing["games"] = missing["games"] + cached_games
        if cached is not None:
            missing = {key: np.concatenate([cached[key], missing[key]]) for key in missing}
        cached = missing
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name and renamed, so that programs that run at
        # the same time never read a half-written file.
        partial = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(partial, **cached, **parameters)
        os.replace(partial, path)

    keep = cached["games"] < num_games
    return {key: value[keep] for key, value in cached.items()}
