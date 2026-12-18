"""NumPy-only RoboCasa transforms shared by training and simulator clients."""
import numpy as np

LEGACY_CONTRACT = "robocasa365-native-v1"
MINMAX_CONTRACT = "robocasa365-native-minmax-v2"
STATE_DIMS = (3, 4, 3, 4, 2)


def normalize_state(state, stats):
    x = np.asarray(state, dtype=np.float32)
    mode = stats.get("normalization_mode", "min_max")
    if mode != "min_max":
        raise ValueError(f"Unsupported RoboCasa state normalization: {mode}")
    lo, hi = np.asarray(stats["min"]), np.asarray(stats["max"])
    span = hi - lo
    out = np.zeros_like(x)
    np.divide(2 * (x - lo), span, out=out, where=span > 0)
    out[..., span > 0] -= 1
    return out


def minmax_action(action, stats, *, inverse=False):
    """Match upstream Normalizer(min_max), including constant dimensions.

    No clipping or binary thresholding: the Gym converter handles native
    gripper/mode commands after inverse normalization.
    """
    x = np.asarray(action, dtype=np.float32)
    lo = np.asarray(stats["min"], dtype=x.dtype)
    hi = np.asarray(stats["max"], dtype=x.dtype)
    mask = hi != lo
    if inverse:
        return (x + 1) / 2 * (hi - lo) + lo
    out = np.zeros_like(x)
    out[..., mask] = 2 * (x[..., mask] - lo[mask]) / (hi - lo)[mask] - 1
    return out
