"""Backend registry with lazy imports (torch stays unimported on the test side)
and process-level instance caching (the model stays warm across jobs in a
long-lived worker process)."""

_INSTANCES: dict = {}


def get_backend(name: str):
    if name in _INSTANCES:
        return _INSTANCES[name]
    if name == "trellis2_mv":
        from .trellis2_mv import Trellis2MultiViewBackend
        _INSTANCES[name] = Trellis2MultiViewBackend()
    elif name == "reconviagen":
        from .reconviagen import ReconViaGenBackend
        _INSTANCES[name] = ReconViaGenBackend()
    else:
        raise ValueError(f"unknown backend: {name}")
    return _INSTANCES[name]
