import torch
from torch import nn
from source.code.networks.core.modules import ResNet


class ConvNet(nn.Module):
    """Convolutional policy network for small Crafter.

    The network takes encoded observations of shape (N, C_in, 9, 9), see
    ``networks.crafter.utils.encode_observation``. Where N is batch size.

    The network structure is:

    encoded observations (N, C_in, 9, 9) ->
    Conv2d with kernel 1 (C_in -> C) ->
    ResNet body (the same as for Go) ->
    processed_embeddings (N, C, 9, 9) ->
    head -> action logits (N, num_actions)

    Unlike in Go, an action is not a point of the board, so the network needs a
    head of its own that turns all the cells into one decision:

    - ``head="mean"``: the mean of every channel over the 81 cells (N, C) ->
      torch.nn.Linear(C, num_actions). The same picture anywhere in the view
      gives the same decision.
    - ``head="flatten"``: all channels of all cells in one vector (N, C * 81) ->
      torch.nn.Linear(C * 81, num_actions). The decision can depend on where
      things are, for example on which side of the agent a tree grows.

    Parameters
    ----------
    in_channels : int
        Number of channels of the encoded observation,
        ``crafter_env.NUM_CHANNELS``.
    mid_channels : int
        Width ``C`` of the features, the size of the vector kept for every
        cell.
    num_actions : int
        Number of actions, ``crafter_env.NUM_ACTIONS``.
    head : str
        ``"mean"`` or ``"flatten"``, see above.
    view_size : int
        Side of the view, ``crafter_env.VIEW_SIZE``; the ``"flatten"`` head
        needs it to know the number of its inputs.
    kwargs
        Arguments of the ResNet body, for example ``n_modules=[4]`` and the
        ``kernel_size`` and ``padding`` of its convolutions.

    Raises
    ------
    ValueError
        If ``head`` is not ``"mean"`` or ``"flatten"``.

    Notes
    -----
    The network uses batch normalization. Call ``.eval()`` before playing, and
    use batches of at least two observations while training.
    """
    def __init__(self,
                 in_channels,
                 mid_channels,
                 num_actions,
                 head="mean",
                 view_size=9,
                 **kwargs):
        super().__init__()
        if head not in ("mean", "flatten"):
            raise ValueError(f"head must be 'mean' or 'flatten', got {head!r}.")
        self.head = head
        self.num_actions = num_actions

        # Project input channels to the ResNet width
        self.input_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1)

        # Process spatial features using ResNet
        self.body = ResNet(n_channels=[mid_channels],**kwargs)

        # Convert spatial features to action logits
        if head == "mean":
            self.output_layer = nn.Linear(mid_channels, num_actions)
        else:
            self.output_layer = nn.Linear(mid_channels * view_size * view_size, num_actions)

    def __call__(self, signal):
        """Compute the logits of all actions for a batch of observations.

        Parameters
        ----------
        signal : torch.Tensor
            Encoded observations of shape ``(N, in_channels, H, W)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(N, num_actions)``.
        """
        # (N, C_in, 9, 9)
        signal = self.input_conv(signal)

        # (N, middle_channels, 9, 9)
        signal = self.body(signal)

        if self.head == "mean":
            # (N, middle_channels)
            signal = signal.mean(dim=(2, 3))
        else:
            # (N, middle_channels * 81)
            signal = torch.flatten(signal, start_dim=1)

        # (N, num_actions)
        logits = self.output_layer(signal)

        return logits
