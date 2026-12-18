"""Change estimate() to try one new estimator using only RGB and intrinsics."""
from geometry.observer import support_only


def estimate(rgb, K):
    # Return right, down and forward components in meters.
    return support_only(rgb, K)
