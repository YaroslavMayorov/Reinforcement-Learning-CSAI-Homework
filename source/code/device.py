"""Choose the device that trains the networks: CPU, NVIDIA GPU, TPU or Apple GPU."""
import torch

AUTO_ORDER = ('cuda', 'xla', 'mps', 'cpu')
DESCRIPTIONS = {
    'cpu': 'CPU',
    'cuda': 'NVIDIA GPU (CUDA)',
    'xla': 'TPU (torch_xla)',
    'mps': 'Apple GPU (Metal)',
}


def _xla_device():
    """The TPU device of ``torch_xla``, or ``None`` when the package is missing."""
    try:
        import torch_xla
    except ImportError:
        return None
    if hasattr(torch_xla, 'device'):
        return torch_xla.device()
    import torch_xla.core.xla_model as xla_model
    return xla_model.xla_device()


def _availability(name):
    """``(device or None, reason)``: the device if it can be used here."""
    if name == 'cpu':
        return torch.device('cpu'), ''
    if name == 'cuda':
        if torch.cuda.is_available():
            return torch.device('cuda'), ''
        return None, 'no NVIDIA GPU or no CUDA build of PyTorch'
    if name == 'mps':
        if torch.backends.mps.is_available():
            return torch.device('mps'), ''
        return None, ('the Apple GPU works only when Python runs on macOS itself '
                      '(not in a Linux container) with an arm64 build of PyTorch')
    if name == 'xla':
        device = _xla_device()
        if device is not None:
            return device, ''
        return None, 'the optional package torch_xla is not installed'
    raise ValueError(f"unknown device {name!r}: use 'auto' or one of {AUTO_ORDER}")


def select_device(name='auto'):
    """Turn the notebook's ``DEVICE`` setting into a ``torch.device``.

    ``'auto'`` takes the first available of ``'cuda'`` (NVIDIA GPU),
    ``'xla'`` (TPU), ``'mps'`` (Apple GPU) and ``'cpu'``. The Apple Neural
    Engine cannot be used: PyTorch has no backend for it.

    Parameters
    ----------
    name : str
        ``'auto'``, ``'cpu'``, ``'cuda'``, ``'xla'`` or ``'mps'``.

    Returns
    -------
    torch.device
        The device to train on.

    Raises
    ------
    ValueError
        If ``name`` is unknown, or the device it names is not available
        here; the message says why.

    Examples
    --------
    >>> select_device('cpu')
    device(type='cpu')
    """
    if name == 'auto':
        for candidate in AUTO_ORDER:
            device, _ = _availability(candidate)
            if device is not None:
                return device
    device, reason = _availability(name)
    if device is None:
        raise ValueError(f"device {name!r} is not available: {reason}. "
                         "Use DEVICE = 'auto' or 'cpu'.")
    return device


def describe(device):
    """A short name of ``device`` for the notebook, e.g. ``'mps (Apple GPU (Metal))'``."""
    return f'{device} ({DESCRIPTIONS.get(device.type, device.type)})'
