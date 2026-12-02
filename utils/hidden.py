import json
import os
import sys
import importlib
import importlib.util
import typing
import re
import types
import urllib.request
from pathlib import Path

try:
    import source
except ImportError:
    source = None

def get_running_notebook_path() -> typing.Optional[str]:
    """Ask the local Jupyter server which notebook file owns this kernel."""
    try:
        import ipykernel
        connection_file = Path(ipykernel.get_connection_file()).name
        kernel_id = re.search(r"kernel-(.*)\.json", connection_file).group(1)
    except Exception:
        return None

    try:
        from jupyter_server import serverapp as jupyter_serverapp
        servers = list(jupyter_serverapp.list_running_servers())
    except ImportError:
        try:
            from notebook import notebookapp as jupyter_serverapp
            servers = list(jupyter_serverapp.list_running_servers())
        except ImportError:
            servers = []

    for server in servers:
        try:
            url = server["url"] + "api/sessions"
            if server.get("token"):
                url += "?token=" + server["token"]
            with urllib.request.urlopen(url, timeout=2) as response:
                sessions = json.load(response)
            for session in sessions:
                if session["kernel"]["id"] == kernel_id:
                    return session["notebook"]["path"]
        except Exception:
            continue
    return None

def get_running_file_name(
    caller_frame: types.FrameType,
) -> typing.Optional[str]:
    """Return the name of the notebook or script that runs ``caller_frame``.

    The sources are tried from the most direct to the least direct one:

    1. ``CURRENT_NOTEBOOK``, set by the checker's notebook runner.
    2. ``__vsc_ipynb_file__`` in the notebook namespace (VS Code).
    3. ``__file__`` of the caller: a script started from the console.
    4. The file of the caller's code, if it is a real ``.py`` file and not
       a temporary file that ``ipykernel`` makes for a notebook cell.
    5. ``JPY_SESSION_NAME``, set by a Jupyter server for its notebook kernels.
       It is read after the script checks, because a script started from a
       notebook inherits this variable from the kernel.
    6. A question to the running Jupyter server.

    Returns
    -------
    str or None
        Path or name of the running file, ``None`` when no source knows it.
    """
    name = (
        os.environ.get('CURRENT_NOTEBOOK')
        or caller_frame.f_globals.get('__vsc_ipynb_file__')
        or caller_frame.f_globals.get('__file__')
    )
    if name:
        return name

    caller_path = Path(caller_frame.f_code.co_filename)
    is_cell_file = caller_path.parent.name.startswith("ipykernel_")
    if caller_path.suffix == ".py" and not is_cell_file:
        return str(caller_path)

    return os.environ.get('JPY_SESSION_NAME') or get_running_notebook_path()

def detect() -> bool:
    """Return whether the calling notebook or Python script is hidden.

    A notebook or script is hidden when its filename starts with a dot.

    Returns
    -------
    bool
        ``True`` when the caller is a hidden notebook or Python script.

    Examples
    --------
    Calling ``detect()`` from ``.task.py`` returns ``True``, while calling it
    from ``task.py`` returns ``False``.
    """
    name = get_running_file_name(sys._getframe(1))
    return bool(name and Path(name).name.startswith("."))

def replace_code() -> None:
    print("REPLACING CODE")
    if source is None:
        return

    src_dir = Path(source.__file__).resolve().parent
    hidden_dir = src_dir / ".code"
    init_file = hidden_dir / "__init__.py"

    # Remove the normal source.code package and all its imported submodules.
    for module_name in list(sys.modules):
        if module_name == "source.code" or module_name.startswith("source.code."):
            del sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(
        "source.code",
        init_file,
        submodule_search_locations=[str(hidden_dir)],
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load hidden package from {hidden_dir}")

    hidden_code = importlib.util.module_from_spec(spec)

    # Register before executing so relative imports inside .code work.
    sys.modules["source.code"] = hidden_code
    source.code = hidden_code

    try:
        spec.loader.exec_module(hidden_code)
    except Exception:
        sys.modules.pop("source.code", None)
        raise
