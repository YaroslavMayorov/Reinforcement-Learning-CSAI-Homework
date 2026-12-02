"""The expert of the Crafter imitation task: a script, and its demonstrations.

The expert looks only at the terrain, the creatures and the inventory. It
walks to the nearest tree and collects wood, places a table when it has 3
wood, makes a wood pickaxe at the table, then collects stone. When none of
this is in sight, it explores: it walks straight on and turns clockwise when
blocked. It ignores food, water, sleep and zombies.
"""

from collections import deque

import numpy as np

from ..progress import ProgressBar
from . import crafter_env

LEFT, RIGHT, UP, DOWN, DO, PLACE_TABLE, MAKE_PICKAXE = range(crafter_env.NUM_ACTIONS)
CENTER = crafter_env.VIEW_RADIUS
WALKABLE = (2, 4, 5)  # grass, path, sand
TREE, STONE, TABLE = 6, 3, 11
CLOCKWISE = (RIGHT, DOWN, LEFT, UP)
BLOCKED = 14  # in the expert's view: a cell with a creature, a plant or an arrow
AGENT_VALUE = 19  # in the expert's view: the agent, plus its heading


def _is_walkable(map_view, x, y):
    return 0 <= x < crafter_env.VIEW_SIZE and 0 <= y < crafter_env.VIEW_SIZE \
        and map_view[x, y] in WALKABLE


def _search(map_view, is_goal_cell):
    """Breadth-first search from the agent to the nearest cell accepted by is_goal_cell.

    Returns ``(first_move, found)``: the first move on the way (``None`` if
    the agent already stands there) and whether such a cell is reachable.
    """
    queue = deque([(CENTER, CENTER)])
    first_move = {(CENTER, CENTER): None}
    while queue:
        x, y = queue.popleft()
        if is_goal_cell(x, y):
            return first_move[(x, y)], True
        for action, (dx, dy) in enumerate(crafter_env.HEADINGS):
            next_cell = (x + dx, y + dy)
            if next_cell not in first_move and _is_walkable(map_view, *next_cell):
                first_move[next_cell] = action if first_move[(x, y)] is None else first_move[(x, y)]
                queue.append(next_cell)
    return None, False


def _is_next_to(map_view, x, y, target_value, offsets):
    return any(
        0 <= x + dx < crafter_env.VIEW_SIZE and 0 <= y + dy < crafter_env.VIEW_SIZE
        and map_view[x + dx, y + dy] == target_value
        for dx, dy in offsets
    )


def _go_and_interact(map_view, target_value):
    """Walk next to the nearest target cell, turn to it and press 'do'."""
    heading = int(map_view[CENTER, CENTER]) - AGENT_VALUE
    first_move, found = _search(
        map_view, lambda x, y: _is_next_to(map_view, x, y, target_value, crafter_env.HEADINGS))
    if not found:
        return None
    if first_move is not None:
        return first_move
    dx, dy = crafter_env.HEADINGS[heading]
    if map_view[CENTER + dx, CENTER + dy] == target_value:
        return DO
    for action, (dx, dy) in enumerate(crafter_env.HEADINGS):
        if map_view[CENTER + dx, CENTER + dy] == target_value:
            return action
    return None


def _go_next_to_table(map_view):
    """Walk to a cell within one step (also diagonally) of the table."""
    around = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    first_move, found = _search(
        map_view, lambda x, y: _is_next_to(map_view, x, y, TABLE, around))
    return first_move if found else None


def _explore(map_view):
    """Walk straight ahead and turn clockwise when blocked."""
    heading = int(map_view[CENTER, CENTER]) - AGENT_VALUE
    start = CLOCKWISE.index(heading)
    for offset in range(4):
        action = CLOCKWISE[(start + offset) % 4]
        dx, dy = crafter_env.HEADINGS[action]
        if _is_walkable(map_view, CENTER + dx, CENTER + dy):
            return action
    return LEFT


def expert_action(maps, features):
    """The action of the expert for one observation of ``CrafterEnv``.

    Parameters
    ----------
    maps : numpy.ndarray
        Shape ``(4, 9, 9)``, the map layers around the agent.
    features : numpy.ndarray
        Shape ``(NUM_FEATURES,)``, the inventory first (see ``crafter_env.FEATURE_NAMES``).

    Returns
    -------
    int
        An action ``0 .. NUM_ACTIONS - 1``.
    """
    wood, _, pickaxe, *_ = (int(value) for value in features)
    terrain, objects = maps[0], maps[1]
    heading = int(objects[CENTER, CENTER]) - crafter_env.AGENT
    map_view = np.where(objects > 0, BLOCKED, terrain)
    map_view[CENTER, CENTER] = AGENT_VALUE + heading
    window = map_view[CENTER - 1:CENTER + 2, CENTER - 1:CENTER + 2]
    action = None
    if pickaxe >= 1:
        action = _go_and_interact(map_view, STONE)
    elif (map_view == TABLE).any():
        if (window == TABLE).any() and wood >= 1:
            return MAKE_PICKAXE
        action = _go_next_to_table(map_view) if wood >= 1 else _go_and_interact(map_view, TREE)
    elif wood >= 3:
        dx, dy = crafter_env.HEADINGS[heading]
        if map_view[CENTER + dx, CENTER + dy] in WALKABLE:
            return PLACE_TABLE
    else:
        action = _go_and_interact(map_view, TREE)
    return _explore(map_view) if action is None else action


def generate_demonstrations(num_games, seed=0, show_progress=True):
    """Demonstrations of the expert: one episode of ``CrafterEnv`` per game.

    Game ``i`` is played in the world of the seed ``seed + i`` and lasts
    until the agent dies or ``crafter_env.EPISODE_LENGTH`` steps have passed.
    100 games take about 10 seconds.

    Parameters
    ----------
    num_games : int
        Number of games.
    seed : int
        Seed of the first game.
    show_progress : bool
        Show a progress bar of the games, the time left and the steps so far.

    Returns
    -------
    dict
        One row per step of the expert, as ``CrafterEnv`` gives them:
        ``"maps"`` (``(N, 4, 9, 9)``), ``"features"`` (``(N,
        NUM_FEATURES)``), and ``"actions"`` (int64, ``(N,)``) and
        ``"games"`` (int64, ``(N,)``, the game ``0 .. num_games - 1`` of every
        step).

    Examples
    --------
    >>> data = generate_demonstrations(num_games=2)
    >>> len(data["maps"]) == len(data["actions"]) == len(data["games"])
    True
    """
    env = crafter_env.CrafterEnv()
    bar = ProgressBar(num_games, "expert games", enabled=show_progress)
    maps, features, actions, games = [], [], [], []
    for game in range(num_games):
        map_view, feature_vector = env.reset(seed + game)
        done = False
        while not done:
            action = expert_action(map_view, feature_vector)
            maps.append(map_view)
            features.append(feature_vector)
            actions.append(action)
            games.append(game)
            map_view, feature_vector, done = env.step(action)
        bar.update(steps=len(actions))
    return {
        "maps": np.stack(maps),
        "features": np.stack(features),
        "actions": np.array(actions, dtype=np.int64),
        "games": np.array(games, dtype=np.int64),
    }
