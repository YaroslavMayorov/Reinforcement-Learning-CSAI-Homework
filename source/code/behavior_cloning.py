"""Behavior cloning pieces shared by the Go and the Crafter notebooks.

Behavior cloning is supervised learning: the observation is the input and the
action of the expert is the label. Everything that does not depend on the game
lives here; the game-specific parts (how to encode an observation, which
network to use, how to pick a legal action) live in ``go_cloning.py`` and
``crafter_cloning.py``.
"""
