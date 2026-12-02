from torch import nn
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
        ## YOUR CODE HERE
        ## Initialize the necessary layers
        # -- start --
        self.layers = nn.Sequential()
        self.embedder = nn.Embedding(num_embeddings=in_channels, embedding_dim=mid_channels)
        self.feature_embedder = nn.Conv2d(2, mid_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.feature_embedder.weight)
        self.body = source.code.networks.core.modules.ResNet([mid_channels], **kwargs)
        self.classifier = nn.Linear(mid_channels, 1)
        self.pass_classifier = nn.Linear(mid_channels, 1)
        return
        # -- end --
        # Placeholder until the layers are written (then delete it): one linear layer,
        # the same for every point, from the label of the point to its logit. It trains,
        # but it cannot play Go.
        self.placeholder = nn.Linear(1, 1)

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
        ## YOUR CODE HERE
        ## Code the forward pass of the network
        # -- start --
        features = signal[:, 1:] if signal.ndim == 4 else None
        board = signal[:, 0].long() if features is not None else signal.long()
        signal = self.embedder(board).transpose(1, -1)
        if features is not None:
            signal = signal + self.feature_embedder(features)
        signal = self.body(signal)
        # print(signal.shape, '<- body output')
        signal = signal.transpose(1, -1)
        signal = signal.flatten(start_dim=1, end_dim=2)
        signal = torch.cat([
            self.classifier(signal),
            self.pass_classifier(signal.mean(dim=1, keepdim=True))], dim=1)
        signal = signal[..., 0]
        return signal
        # -- end --
        # Placeholder until the forward pass is written (then delete it): the placeholder
        # layer on the label of every point; the pass gets the mean of their logits.
        board = signal[:, 0] if signal.ndim == 4 else signal
        points = self.placeholder(board.flatten(start_dim=1).float()[..., None])[..., 0]
        return torch.cat([points, points.mean(dim=1, keepdim=True)], dim=1)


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
