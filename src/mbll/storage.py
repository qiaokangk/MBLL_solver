"""Atomic numeric/metadata output, always rooted in the input case directory."""
from pathlib import Path
import json
import os
import tempfile
import numpy as np


def _atomic(path, writer, *, binary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'wb' if binary else 'w'
    kwargs = {} if binary else {'encoding': 'utf-8'}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, prefix='.'+path.name+'.',
                                         delete=False, **kwargs) as stream:
            temporary = Path(stream.name)
            writer(stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return path


def save_npz(path, **arrays):
    return _atomic(path, lambda stream: np.savez_compressed(stream, **arrays), binary=True)


def save_json(path, value):
    return _atomic(path, lambda stream: stream.write(json.dumps(value, indent=2,
                   ensure_ascii=False, allow_nan=False)+'\n'), binary=False)


def save_text(path, text):
    return _atomic(path, lambda stream: stream.write(text), binary=False)


def save_table(path, data, header):
    return _atomic(path, lambda stream: np.savetxt(stream, data, fmt='%.16e', header=header), binary=False)
