"""Immutable numeric storage for prepared PG 0.1.4 parameter banks."""
import numpy as np

TEXTURE_WIDTH = 512


def _immutable_bytes_backed(data):
    owner = data
    while True:
        if isinstance(owner, np.ndarray):
            if owner.flags.writeable or owner.base is None:
                return False
            owner = owner.base
        elif isinstance(owner, memoryview):
            if not owner.readonly:
                return False
            owner = owner.obj
        else:
            return isinstance(owner, bytes)


def readonly(value, dtype=np.float64):
    """Freeze a numeric array, sharing only contiguous, immutable byte storage."""
    data = np.asarray(value, dtype=dtype)
    if data.flags.c_contiguous and _immutable_bytes_backed(data):
        return data.view()
    return np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)
