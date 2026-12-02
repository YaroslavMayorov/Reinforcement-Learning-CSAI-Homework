"""Training and plotting helpers for reinforcement learning lessons."""

from pathlib import Path

import matplotlib
from matplotlib import font_manager


def _ensure_plot_fonts():
    """Register Matplotlib's bundled fonts if the shared cache omitted them."""
    required = ("DejaVu Sans", "cmmi10")
    try:
        for family in required:
            font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for font_path in font_dir.glob("*.ttf"):
            font_manager.fontManager.addfont(font_path)
        for family in required:
            font_manager.findfont(family, fallback_to_default=False)


_ensure_plot_fonts()

from . import callbacks
from . import trainer
from . import train_loop
from . import utils
from . import tasks
from . import policy_gradient
