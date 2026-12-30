"""RoboTwin official-style normalization in native [L6,Lg,R6,Rg] order.

Binary gripper encoding intentionally changes intermediate commands. This is
an explicit recipe variant, not an invertible rescaling of the old labels.
"""
import numpy as np

GRIPPER = np.array([6, 13])
JOINTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])


class JointMinMaxBinaryGripper:
    def __init__(self, minimum, maximum):
        self.minimum = np.asarray(minimum, dtype=np.float32)
        self.maximum = np.asarray(maximum, dtype=np.float32)
        assert self.minimum.shape == self.maximum.shape == (14,)
        assert np.isfinite(self.minimum).all() and np.isfinite(self.maximum).all()
        assert (self.maximum >= self.minimum).all()
        self.span = self.maximum - self.minimum
        self.varying = JOINTS[self.span[JOINTS] != 0]
        self.constant = JOINTS[self.span[JOINTS] == 0]

    def encode(self, action):
        x = np.asarray(action, dtype=np.float32)
        assert x.shape[-1] == 14 and np.isfinite(x).all()
        y = np.zeros_like(x)
        j = self.varying
        y[..., j] = 2 * (x[..., j] - self.minimum[j]) / self.span[j] - 1
        y[..., GRIPPER] = x[..., GRIPPER] > 0.5
        return y

    def decode(self, prediction):
        x = np.asarray(prediction, dtype=np.float32)
        assert x.shape[-1] == 14 and np.isfinite(x).all()
        y = (x + 1) * self.span / 2 + self.minimum
        y[..., GRIPPER] = x[..., GRIPPER] > 0.5
        return y
