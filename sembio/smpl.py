"""Read the licensed SMPL v1 legacy pickle without changing the NumPy installation."""
from contextlib import contextmanager
from threading import RLock

import numpy as np

_LOAD_LOCK = RLock()


@contextmanager
def legacy_smpl_numpy():
    # Chumpy 0.70 imports these names when a v1 model is unpickled.
    aliases = {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}
    with _LOAD_LOCK:
        missing = {name: value for name, value in aliases.items() if name not in vars(np)}
        vars(np).update(missing)
        try:
            yield
        finally:
            for name in missing:
                delattr(np, name)
