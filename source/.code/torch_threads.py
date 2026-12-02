"""How many threads torch uses while a policy plays."""

import contextlib

import torch


@contextlib.contextmanager
def single_thread():
    """Run torch on one thread inside the ``with`` block.

    A policy that plays chooses one action at a time, from one observation.
    For such tiny inputs, splitting the work between many threads costs more
    than the work itself: one thread makes a move of a Go policy about 15
    times faster (0.7 ms instead of 11 ms on 18 cores). Training on batches
    keeps all threads, so the old number of threads is restored at the end.

    Examples
    --------
    >>> with single_thread():
    ...     rate = go_env.win_rate(agent, seeds)
    """
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(num_threads)

