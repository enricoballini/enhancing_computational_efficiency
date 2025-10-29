from typing import Any, Optional

import numpy as np


def compute_tangent(
    pts: np.ndarray[Any, np.dtype[np.float64]], check: bool = True
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Compute a tangent vector of a set of points that are aligned along a 1d line.

    Parameters:
        pts: ``shape=(3, np)``

            Array representing the points.
        check: ``default=True``

            Do sanity check on the result.

    Returns:
        An array with ``shape=(3,)`` representing the tangent.

    """

    mean_pts = np.mean(pts, axis=1).reshape((-1, 1))
    # Set of possible tangent vector. We can pick any of these, as long as it
    # is nonzero
    tangent = pts - mean_pts
    # Find the point that is the furthest away from the mean point
    max_ind = np.argmax(np.sum(tangent**2, axis=0))
    tangent = tangent[:, max_ind]
    if check:
        assert not np.allclose(tangent, np.zeros(3))
    return tangent / np.linalg.norm(tangent)
