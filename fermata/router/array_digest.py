"""Hash array values, dtype and shape across the simulator and selector environments."""
import hashlib
import numpy as np


def digest(array):
    a=np.ascontiguousarray(array)
    h=hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()

def group_digest(arrays):
    """Bind the field names, dimensions, dtypes and contents of a state."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode() + b'\0' + a.dtype.str.encode() + str(a.shape).encode() + b'\0')
        h.update(a.tobytes())
    return h.hexdigest()
