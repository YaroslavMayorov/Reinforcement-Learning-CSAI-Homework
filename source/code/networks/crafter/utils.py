import torch

from ... import rl
from ...simulators import crafter_env


def encode_observation(maps, features):
    """Encode Crafter observations as images with ``NUM_CHANNELS`` channels.

    Parameters
    ----------
    maps : numpy.ndarray
        Shape ``(N, 4, 9, 9)``: terrain, objects, object health and object timer.
    features : numpy.ndarray
        Shape ``(N, NUM_FEATURES)``: inventory, vital signs, sleeping, daylight
        and the logs of the progress of the episode (``FEATURE_NAMES``).

    Returns
    -------
    torch.Tensor
        ``float32`` tensor of shape ``(N, NUM_CHANNELS, 9, 9)``: one-hot terrain, one-hot
        objects, health (scaled to 0..1), timer, and every feature (scaled to
        0..1) copied into all 81 cells, so that the convolutions see it everywhere.
    """
    maps = torch.as_tensor(maps).float()
    terrain = rl.utils.encode_board(maps[:, 0], crafter_env.NUM_TERRAIN_CLASSES)
    objects = rl.utils.encode_board(maps[:, 1], crafter_env.NUM_OBJECT_CLASSES)
    health = maps[:, 2:3] / crafter_env.MAX_FEATURE_VALUE
    timer = maps[:, 3:4]
    values = torch.as_tensor(features).float() / crafter_env.MAX_FEATURE_VALUE
    feature_planes = values[:, :, None, None].expand(
        -1, -1, crafter_env.VIEW_SIZE, crafter_env.VIEW_SIZE
    )
    return torch.cat([terrain, objects, health, timer, feature_planes], dim=1)


def choose_action(policy, map_view, feature_vector, T=0):
    """Choose an action of ``policy`` for one Crafter observation.

    The plan:
    - encode the observation (``encode_observation``, a batch of one)
    - infer the policy
    - sample from the resulting logits (should use rl.utils.sample_action)

    In Crafter every action is allowed in every situation, so, unlike in Go,
    nothing has to be masked.

    Parameters
    ----------
    policy : torch.nn.Module
        Maps encoded observations to the logits of all actions.
    map_view : numpy.ndarray
        Map of shape ``(4, 9, 9)`` around the agent.
    feature_vector : numpy.ndarray
        Features of shape ``(NUM_FEATURES,)``.
    T : float
        Temperature of the choice, see ``rl.utils.sample_action``. ``T = 0``
        always takes the most likely action.

    Returns
    -------
    int
        Index of the chosen action.
    """
    # Get the device of the policy
    device = next(policy.parameters()).device

    # Encode the observation as a batch of one
    signal = encode_observation(
        map_view[None, ...],
        feature_vector[None, ...]
    ).to(device)

    # Infer action logits
    policy.eval()
    with torch.no_grad():
        logits = policy(signal).squeeze(0)

    # Sample an action
    action = rl.utils.sample_action(logits, T)

    return action
