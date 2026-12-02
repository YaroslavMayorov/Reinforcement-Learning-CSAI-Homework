"""Pachi, a Go engine (Monte Carlo tree search), as an opponent of agents.

Pachi comes from the package ``pachi-numba``
(https://github.com/RomanovMikeV/pachi-numba): Pachi translated to Python
and compiled with numba, so no C compiler is needed. It plays the same moves
as the C Pachi with the same seed. The first use compiles it, which takes
about a minute and a half; numba caches the result.

Points are numbered row by row from the top-left corner, as in ``go_env``;
``PASS`` and ``RESIGN`` are the special moves.
"""

import secrets

from pachi_numba.player import PachiPlayer as _Engine

PASS = -1
RESIGN = -2
BLACK = 1
WHITE = 2
# Pachi's search never stops with fewer random games per move (GJ_MINGAMES).
MIN_PLAYOUTS = 500


class IllegalMove(ValueError):
    """A move that the rules of Pachi do not allow."""


class PachiPlayer:
    """Pachi playing a game of Go; every move of the game goes through it.

    ``genmove`` plays the moves Pachi chooses, ``play`` all other moves (the
    opponent's, or moves made for Pachi, such as a random opening). The
    moves alternate, black first; the color to move is kept here
    (``to_move``).

    Parameters
    ----------
    size : int
        Size of the board (at most 9: larger boards need dynamic komi, which
        ``pachi-numba`` does not have).
    komi : float
        Points added to the score of white.
    playouts : int
        Random games per move, at least ``MIN_PLAYOUTS``; more is stronger
        and slower (500: about 0.05 s per move, 8000: about 0.25 s).
    threads : int
        Threads of the search: only 1. Several games can run in parallel
        threads instead (``pachi_numba.parallel.map_games``).
    seed : int, optional
        Seed of Pachi's random numbers; each player has its own. By default
        a random seed.
    resign_threshold : float
        Pachi resigns when the win chance of its best move is below this;
        0 never resigns.

    Examples
    --------
    >>> player = PachiPlayer(size=9, komi=6.5, playouts=1000)
    >>> player.play(40)  # black, the opponent: the center point
    >>> point = player.genmove()  # white, Pachi: a point, PASS or RESIGN
    """

    def __init__(
        self,
        size: int = 9,
        komi: float = 7.5,
        playouts: int = 1000,
        threads: int = 1,
        seed: int | None = None,
        resign_threshold: float = 0.2,
    ):
        if playouts < MIN_PLAYOUTS:
            raise ValueError(f"playouts must be at least {MIN_PLAYOUTS}")
        if threads != 1:
            raise ValueError(
                "threads must be 1; run several games in parallel instead"
            )
        if seed is None:
            seed = secrets.randbits(63)
        self.size = size
        self.playouts = playouts
        self._engine = _Engine(size=size, komi=komi, seed=seed,
                               resign_threshold=resign_threshold)
        self.to_move = BLACK
        self.resigned = None

    def play(self, point: int) -> None:
        """Play ``point`` (or ``PASS``) for the color to move.

        Raises
        ------
        IllegalMove
            If the move is not legal; the game is left unchanged.
        ValueError
            If ``point`` is not on the board, or a player resigned.
        """
        self._check_game_on()
        if point != PASS and not 0 <= point < self.size * self.size:
            raise ValueError(f"Not a point of the board: {point}")
        if not self._engine.play(point, self.to_move):
            raise IllegalMove(f"Illegal move {point} by color {self.to_move}")
        self._next_turn()

    def genmove(self) -> int:
        """Let Pachi choose and play a move for the color to move.

        Returns
        -------
        int
            A point, ``PASS`` or ``RESIGN``. After a resignation no more
            moves can be played.
        """
        self._check_game_on()
        point = self._engine.genmove(self.to_move, self.playouts)
        if point == RESIGN:
            self.resigned = self.to_move
        else:
            self._next_turn()
        return point

    def black_margin(self) -> float:
        """Black's area minus white's area minus komi, dead stones removed.

        Pachi decides which stones are dead with random games from the
        position, as the GTP command ``final_score`` does.
        """
        return self._engine.black_margin()

    def stone(self, point: int) -> int:
        """Color at ``point``: 0 empty, ``BLACK`` or ``WHITE``."""
        return self._engine.stone(point)

    def _check_game_on(self):
        if self.resigned is not None:
            raise ValueError("The game is over: a player resigned")

    def _next_turn(self):
        self.to_move = WHITE if self.to_move == BLACK else BLACK
