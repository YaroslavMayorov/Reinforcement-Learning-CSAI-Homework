from torch import nn
from ..core.modules import ResNet
import source
import torch

class ConvNet(nn.Module):
    """Fully convolutional policy network for a Go board.

    Structure (C = mid_channels, shapes for a batch of N boards):

        input                      (N, 3, 9, 9)    board, komi, captures
        board embedding            (N, C, 9, 9)
        scalar projection          (N, C, 9, 9)
        ResNet body                (N, C, 9, 9)
        |- move head: linear C -> 1, the same for all 81 points   (N, 81)
        |- pass head: mean over the 81 points, then linear C -> 1 (N, 1)
        logits: [81 move logits (row-major), pass logit]          (N, 82)

    A linear layer works on the LAST dimension of its input: put the C
    features of every point last before a head.

    Parameters
    ----------
    in_channels : int
        Number of different labels on the board, ``go_env.NUM_BOARD_CLASSES``
        (empty, own stone, opponent stone, ko point).
    mid_channels : int
        Width ``C`` of the features, the size of the vector kept for every
        point.
    kwargs
        Passed to the ResNet body as ``ResNet([mid_channels], **kwargs)``,
        for example ``n_modules``, ``kernel_size``, ``padding`` and
        ``bottleneck``.

    Notes
    -----
    The network uses batch normalization. Call ``.eval()`` before playing, and
    use batches of at least two boards while training.
    """
    def __init__(self,
                 in_channels,
                 mid_channels,
                 **kwargs):
        super().__init__()

        self.embedder = nn.Embedding(
            num_embeddings=in_channels,
            embedding_dim=mid_channels
        )

        self.feature_embedder = nn.Conv2d(2, mid_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.feature_embedder.weight)
        self.body = ResNet([mid_channels], **kwargs)

        self.move_head = nn.Linear(mid_channels, 1)
        self.pass_head = nn.Linear(mid_channels, 1)

    def __call__(self, signal):
        """Compute the logits of all actions for a batch of boards.

        Parameters
        ----------
        signal : torch.Tensor
            Either board labels of shape ``(N, H, W)`` or a float tensor of
            shape ``(N, 3, H, W)`` containing board labels, signed komi and
            capture difference. The last two planes are normalized.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(N, H * W + 1)``. The first ``H * W`` entries are
            the points in row-major order (``row * W + col``), the last one is
            the pass.

        Notes
        -----
        Inside the body the board is transposed (rows and columns swapped).
        This does not matter for the filters, which are learned. The layout
        is restored before the logits are made, so the order of the output
        matches the actions of the expert.
        """
        features = signal[:, 1:] if signal.ndim == 4 else None
        board = signal[:, 0].long() if features is not None else signal.long()
        signal = self.embedder(board).permute(0, 3, 2, 1)
        if features is not None:
            signal = signal + self.feature_embedder(features)
        signal = self.body(signal)
        signal = signal.permute(0, 3, 2, 1)

        moves = self.move_head(signal).flatten(start_dim=1)
        passes = self.pass_head(signal.mean(dim=(1, 2)))
        return torch.cat([moves, passes], dim=1)


class ValueNet(nn.Module):
    """Value network for a Go board: what the player to move can expect.

    The same body as ``ConvNet`` (the embedding and the ResNet), and one
    number out of the mean of the features of all points:

        input                      (N, 3, 9, 9)    board, komi, captures
        board embedding            (N, C, 9, 9)
        scalar projection          (N, C, 9, 9)
        ResNet body                (N, C, 9, 9)
        mean over the 81 points    (N, C)
        linear C -> 1              (N, 1)

    Parameters
    ----------
    in_channels : int
        Number of different labels on the board, ``go_env.NUM_BOARD_CLASSES``.
    mid_channels : int
        Width ``C`` of the features.
    kwargs
        Passed to the ResNet body, as for ``ConvNet``.
    """
    def __init__(self,
                 in_channels,
                 mid_channels,
                 **kwargs):
        super().__init__()
        self.embedder = nn.Embedding(num_embeddings=in_channels, embedding_dim=mid_channels)
        self.feature_embedder = nn.Conv2d(2, mid_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.feature_embedder.weight)
        self.body = source.code.networks.core.modules.ResNet([mid_channels], **kwargs)
        self.head = nn.Linear(mid_channels, 1)

    def __call__(self, signal):
        """Values of shape ``(N, 1)`` for board or feature-augmented inputs."""
        features = signal[:, 1:] if signal.ndim == 4 else None
        board = signal[:, 0].long() if features is not None else signal.long()
        signal = self.embedder(board).permute(0, 3, 1, 2)
        if features is not None:
            signal = signal + self.feature_embedder(features)
        signal = self.body(signal).mean(dim=(2, 3))
        return self.head(signal)
