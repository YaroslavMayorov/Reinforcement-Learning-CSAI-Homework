"""Game-specific part of behavior cloning for small Crafter."""

import torch
from torch import nn

from . import rl
from .simulators import crafter_env


def encode_observation(maps, features):
    """Encode a Crafter observation as an image with ``NUM_CHANNELS`` channels.

    Parameters
    ----------
    maps : numpy.ndarray
        Shape ``(N, 4, 9, 9)``: terrain, objects, object health and object timer.
    features : numpy.ndarray
        Shape ``(N, NUM_FEATURES)``: inventory, vital signs, sleeping, daylight.

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, 47, 9, 9)``: one-hot terrain, one-hot
        objects, health (scaled to 0..1), timer, and every feature (scaled to
        0..1) copied into all 81 cells, so that the convolutions see it everywhere.
    """
    maps = torch.as_tensor(maps).float()
    terrain = rl.utils.encode_board(
        maps[:, 0], crafter_env.NUM_TERRAIN_CLASSES
    )
    objects = rl.utils.encode_board(
        maps[:, 1], crafter_env.NUM_OBJECT_CLASSES
    )
    health = maps[:, 2:3] / crafter_env.MAX_FEATURE_VALUE
    timer = maps[:, 3:4]
    values = torch.as_tensor(features).float() / crafter_env.MAX_FEATURE_VALUE
    feature_planes = values[:, :, None, None].expand(
        -1, -1, crafter_env.VIEW_SIZE, crafter_env.VIEW_SIZE
    )
    return torch.cat([terrain, objects, health, timer, feature_planes], dim=1)


def build_policy():
    """Create the policy: three 3x3 convolutions and one linear layer.

    Returns
    -------
    torch.nn.Module
        Maps ``(N, 47, 9, 9)`` to logits of shape ``(N, NUM_ACTIONS)``.
    """
    return nn.Sequential(
        nn.Conv2d(crafter_env.NUM_CHANNELS, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * crafter_env.VIEW_SIZE ** 2, crafter_env.NUM_ACTIONS),
    )


def select_action(policy, map_view, feature_vector):
    """Pick the most likely action of ``policy`` for one observation."""
    with torch.no_grad():
        logits = policy(encode_observation(map_view[None], feature_vector[None]))
    return int(logits.argmax(dim=-1))
