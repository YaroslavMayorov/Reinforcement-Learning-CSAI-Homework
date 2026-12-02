"""Building blocks of a pre-activation residual network.

The blocks do not know anything about a game: they work on any
``(N, C, H, W)`` image, so Go, Crafter and other lessons can share them.
"""

from collections.abc import Callable, Sequence
import functools

import torch
from torch import nn


class Residual(nn.Module):
    """Residual block: the input is added to the output of a block.

    Structure:

        output = bypass(x) + block(x)

        bypass = identity          if block.in_channels == block.out_channels
                 linear in -> out  otherwise, over the channels (dimension 1)

    The block works on any number of dimensions after the channels: 2d, 3d,
    4d signals.

    Parameters
    ----------
    block : torch.nn.Module
        Any module that returns a tensor of the same shape as its input.
    """

    def __init__(
            self,
            block: nn.Module):
        super().__init__()
        ## YOUR CODE HERE
        ## Initialize the necessary layers
        # -- start --
        self.block = block
        in_channels = block.in_channels
        out_channels = block.out_channels

        if in_channels != out_channels:
            self.bypass = nn.Linear(in_channels, out_channels)
        else:
            self.bypass = torch.nn.Identity()
        # -- end --

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        signal = x
        ## YOUR CODE HERE
        ## Code the forward pass
        # -- start --
        signal = self.bypass(signal.transpose(1, -1)).transpose(1, -1) + self.block(signal)
        # -- end --
        return signal


class Bottleneck(nn.Module):
    """Bottleneck block: compress the channels, process, expand them again.

    Structure (mid = int(in_channels * bottleneck), rounded down):

        norm(in)  -> linear in  -> mid  (default kernel 1) -> activation
        norm(mid) -> linear mid -> mid  (kwargs: kernel_size=3) -> activation
        norm(mid) -> linear mid -> out  (default kernel 1)

    "linear" is the layer made by ``linear_layer``: a convolution for images
    (the default, kernel 1), ``torch.nn.Linear`` for plain vectors.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels: int
        Number of output channels.
    bottleneck : float
        Factor for intermediate representation. In case < 1 -- compression of signal,
        in case > 1 -- extension of signal (so-called inverted bottleneck).
    norm_layer : callable
        Maps a number of channels to a normalization module.
    linear_layer : callable
        A layer that performs the processing of signal. Examples are: Conv, Linear, depending on the architecture.
        The default is a convolution with kernel 1, which is used for the downscale and the upscale; the middle
        layer receives ``kwargs`` on top of it, so ``kernel_size=3`` there overrides the default kernel.
    activation : callable
        Activation function used in the module
    kwargs:
        set of arguments parametrizing the main processor (Middle linear function). Especially useful in case of
        convolutional networks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bottleneck: float = 0.25,
        norm_layer: Callable[[int], nn.Module] = nn.BatchNorm2d,
        linear_layer: Callable[..., nn.Module] = functools.partial(
            nn.Conv2d, kernel_size=1),
        activation: Callable[[], nn.Module] = nn.GELU,
        **kwargs
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        ## YOUR CODE HERE
        ## Initialize the necessary layers
        # -- start --
        self.bottleneck_block = nn.Sequential(
            norm_layer(in_channels),
            linear_layer(in_channels, int(in_channels * bottleneck)),
            activation(),
            norm_layer(int(in_channels * bottleneck)),
            linear_layer(int(in_channels * bottleneck), int(in_channels * bottleneck), **kwargs),
            activation(),
            norm_layer(int(in_channels * bottleneck)),
            linear_layer(int(in_channels * bottleneck), out_channels),
        )
        # -- end --

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        signal = x
        ## YOUR CODE HERE
        ## Code the forward pass
        # -- start --
        signal = self.bottleneck_block(signal)
        # -- end --
        return signal


class ResNet(nn.Module):
    """Body of a residual network: stages of residual Bottleneck blocks.

    Structure (stage i: width C_i = n_channels[i], n_modules[i] blocks):

        stage 0         n_modules[0] x Residual(Bottleneck C_0 -> C_0)
        stage 0 -> 1    1 x Residual(Bottleneck C_0 -> C_1)
        stage 1         n_modules[1] x Residual(Bottleneck C_1 -> C_1)
        ...

    Every Bottleneck gets the extra keyword arguments. Input
    ``(N, C_0, H, W)``, output ``(N, C_last, H, W)``.

    Parameters
    ----------
    n_channels : sequence of int
        Width of every stage.
    n_modules : sequence of int
        Number of residual blocks in every stage.
    kwargs
        Passed to every Bottleneck, for example ``kernel_size``,
        ``padding`` and ``bottleneck``.
    """

    def __init__(
        self,
        n_channels: Sequence[int],
        n_modules: Sequence[int],
        **kwargs
    ):
        super().__init__()
        self.layers = torch.nn.Sequential()

        self.n_channels = n_channels
        self.n_modules = n_modules

        ## YOUR CODE HERE
        # Initialize the necessary layers
        # -- start --
        for block_idx in range(len(n_channels)):
            channels = n_channels[block_idx]
            for module_idx in range(n_modules[block_idx]):
                bottleneck = Bottleneck(
                    channels,
                    channels,
                    **kwargs
                )
                self.layers.append(Residual(bottleneck))

            if block_idx != len(n_channels) - 1:
                next_channels = n_channels[block_idx + 1]
                bottleneck = Bottleneck(
                    channels,
                    next_channels,
                    **kwargs
                )
                self.layers.append(Residual(bottleneck))

        # -- end --

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        signal = x
        ## YOUR CODE HERE
        # Code forward pass
        # -- start --
        signal = self.layers(signal)
        # -- end --
        return signal

