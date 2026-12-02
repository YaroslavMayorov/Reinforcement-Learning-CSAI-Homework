"""A progress bar for long computations: how much is done and when it ends.

The bar is one line, redrawn in place (also in notebooks)::

    games [##########..........] 12/30  0:34 elapsed, 0:50 left, ends 14:05  win rate 42%

It can be updated from several threads at once (games played in parallel).
"""

from html import escape
import threading
import time
import uuid


def format_duration(seconds: float) -> str:
    """``75`` -> ``"1:15"``, ``3700`` -> ``"1:01:40"``."""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


class ProgressBar:
    """A text progress bar with the estimated time left and end time.

    The time left is estimated from the speed so far. The line is redrawn
    at most every ``redraw_seconds`` (and always at the end), so that a
    notebook is not flooded with output.

    Parameters
    ----------
    total : int
        Number of units of work (games, episodes, optimization steps).
    label : str
        Name of the units, shown before the bar.
    width : int
        Number of characters of the bar.
    redraw_seconds : float
        Minimal time between two redraws.
    enabled : bool
        Whether to show anything; a disabled bar only counts.
    finish_on_total : bool
        Whether reaching ``total`` ends the line; if not, ``close`` ends it
        (e.g. after the numbers of the last epoch are known).
    notebook_display : bool
        Update one notebook output by display ID instead of printing carriage
        returns. In a terminal, use the usual text bar.
    multiline : bool
        Put each metric on its own line in notebook output.

    Examples
    --------
    >>> bar = ProgressBar(total=100, label="games")
    >>> for game in range(100):
    ...     bar.update(win_rate=f"{0.42:.0%}")
    """

    def __init__(
        self,
        total: int,
        label: str,
        width: int = 20,
        redraw_seconds: float = 0.5,
        enabled: bool = True,
        finish_on_total: bool = True,
        notebook_display: bool = True,
        multiline: bool = False,
    ):
        self.total = max(int(total), 1)
        self.label = label
        self.width = width
        self.redraw_seconds = redraw_seconds
        self.enabled = enabled
        self.finish_on_total = finish_on_total
        self.multiline = multiline
        self.done = 0
        self.metrics = {}
        self._start = time.monotonic()
        self._last_draw = -float("inf")
        self._lock = threading.Lock()
        self._finished = False
        self._last_length = 0
        self._notebook_output = False
        self._displayed = False
        if notebook_display and enabled:
            try:
                from IPython import get_ipython
                from IPython.display import HTML, display, update_display
            except ImportError:
                pass
            else:
                if getattr(get_ipython(), "kernel", None) is not None:
                    self._notebook_output = True
                    self._html = HTML
                    self._display = display
                    self._update_display = update_display
                    self._display_id = f"progress-{uuid.uuid4().hex}"

    def update(self, advance: int = 1, **metrics) -> None:
        """Count ``advance`` more units of work and show ``metrics``.

        Metrics are shown as ``name value`` after the times; values are
        shown as given (format them before, e.g. ``loss=f"{loss:.3f}"``).
        A metric keeps its last value until it is given again.
        """
        with self._lock:
            self.done = min(self.done + advance, self.total)
            self.metrics.update(metrics)
            now = time.monotonic()
            is_last = self.finish_on_total and self.done >= self.total
            if is_last or now - self._last_draw >= self.redraw_seconds:
                self._last_draw = now
                self._draw(now, is_last)

    def close(self) -> None:
        """End the line: when the work stops before ``total`` (e.g. a step
        limit), or when the bar does not finish on ``total``."""
        with self._lock:
            if self.enabled and not self._finished and self.done:
                self._draw(time.monotonic(), is_last=True)

    def set_metrics(self, **metrics) -> None:
        """Change the metrics without counting more work (shown at the next redraw)."""
        with self._lock:
            self.metrics.update(metrics)

    def _draw(self, now: float, is_last: bool) -> None:
        if not self.enabled or self._finished:
            return
        elapsed = now - self._start
        filled = self.width * self.done // self.total
        line = (f"{self.label} [{'#' * filled}{'.' * (self.width - filled)}] "
                f"{self.done}/{self.total}  {format_duration(elapsed)} elapsed")
        if is_last:
            line += ", done"
        elif self.done:
            left = elapsed / self.done * (self.total - self.done)
            ends = time.strftime("%H:%M", time.localtime(time.time() + left))
            line += f", {format_duration(left)} left, ends {ends}"
        for name, value in self.metrics.items():
            separator = "\n" if self.multiline and self._notebook_output else "  "
            line += f"{separator}{name.replace('_', ' ')} {value}"
        # "\r" only moves back to the start of the line: spaces cover the
        # rest of a longer previous line.
        padding = " " * max(0, self._last_length - len(line))
        self._last_length = len(line)
        if self._notebook_output:
            content = self._html(
                f'<pre style="margin:0;overflow-x:auto">{escape(line)}</pre>')
            if self._displayed:
                self._update_display(content, display_id=self._display_id)
            else:
                self._display(content, display_id=self._display_id)
                self._displayed = True
        else:
            print("\r" + line + padding, end="\n" if is_last else "", flush=True)
        if is_last:
            self._finished = True
