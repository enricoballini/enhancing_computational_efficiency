from typing import Optional
import numpy as np


def segments_3d(
    start_1: np.ndarray,
    end_1: np.ndarray,
    start_2: np.ndarray,
    end_2: np.ndarray,
    tol: float = 1e-8,
) -> Optional[np.ndarray]:
    """Find intersection points (or segments) of two 3d lines.

    Parameters:
        start_1: ``shape=(3,)``

            Coordinates of start point for first line.
        end_1: ``shape=(3,)``

            Coordinates of end point for first line.
        start_2: ``shape=(3,)``

            Coordinates of start point for first line.
        end_2: ``shape=(3,)``

            Coordinates of end point for first line.
        tol: ``default=1e-8``

            Tolerance for detecting parallel lines.

    Returns:
        Coordinates of intersection points. Shape is ``(3, np)``, where ``np`` is ``1``
        for a point intersection, or ``2`` for a segment intersection. If the lines do
        not intersect, ``None`` is returned.

    """

    # Shorthand for component of start and end points, as well as vectors
    # along lines.
    xs_1 = start_1[0]
    ys_1 = start_1[1]
    zs_1 = start_1[2]

    xe_1 = end_1[0]
    ye_1 = end_1[1]
    ze_1 = end_1[2]

    dx_1 = xe_1 - xs_1
    dy_1 = ye_1 - ys_1
    dz_1 = ze_1 - zs_1

    xs_2 = start_2[0]
    ys_2 = start_2[1]
    zs_2 = start_2[2]

    xe_2 = end_2[0]
    ye_2 = end_2[1]
    ze_2 = end_2[2]

    dx_2 = xe_2 - xs_2
    dy_2 = ye_2 - ys_2
    dz_2 = ze_2 - zs_2

    # The lines are parallel in the x-y plane, but we don't know about the
    # z-direction. Check this.
    deltas_1 = np.array([dx_1, dy_1, dz_1])
    deltas_2 = np.array([dx_2, dy_2, dz_2])

    # Find non-zero elements
    mask_1 = np.abs(deltas_1) > tol
    mask_2 = np.abs(deltas_2) > tol

    # Check for two dimensions that are not parallel with at least one line
    mask_sum = mask_1 + mask_2

    if mask_sum.sum() > 1:
        if mask_sum[0] and mask_sum[1]:
            in_discr = np.array([0, 1])
            not_in_discr = 2
        elif mask_sum[0] and mask_sum[2]:
            in_discr = np.array([0, 2])
            not_in_discr = 1
        else:
            in_discr = np.array([1, 2])
            not_in_discr = 0
    else:
        # We're going to have a zero discriminant anyhow, just pick some dimensions.
        in_discr = np.arange(2)
        not_in_discr = 2

    discr = (
        deltas_1[in_discr[0]] * deltas_2[in_discr[1]]
        - deltas_1[in_discr[1]] * deltas_2[in_discr[0]]
    )

    # An intersection will be a solution of the linear system
    #   xs_1 + dx_1 * t_1 = xs_2 + dx_2 * t_2 (1)
    #   ys_1 + dy_1 * t_1 = ys_2 + dy_2 * t_2 (2)
    #
    # In addition, the solution should satisfy
    #   zs_1 + dz_1 * t_1 = zs_2 + dz_2 * t_2 (3)
    #
    # The intersection is on the line segments if 0 <= (t_1, t_2) <= 1

    # Either the lines are parallel in two directions
    if np.abs(discr) < tol:
        # If the lines are (almost) parallel, there is no single intersection, but it
        # may be a segment.

        # First check if the third dimension is also parallel, if not, no intersection.

        # A first, simple test
        if np.any(mask_1 != mask_2):
            return None

        t = deltas_1[mask_1] / deltas_2[mask_2]

        # Second, test for alignment in all directions
        if t.size == 2 and abs(t[0] - t[1]) > tol:
            return None
        elif t.size == 3 and (abs(t[0] - t[1]) > tol or abs(t[0] - t[2]) > tol):
            return None

        # If we have made it this far, the lines are indeed parallel. Next, check that
        # they lay along the same line.
        diff_start = start_2 - start_1

        dstart_x_delta_x = diff_start[1] * deltas_1[2] - diff_start[2] * deltas_1[1]
        if np.abs(dstart_x_delta_x) > tol:
            return None
        dstart_x_delta_y = diff_start[2] * deltas_1[0] - diff_start[0] * deltas_1[2]
        if np.abs(dstart_x_delta_y) > tol:
            return None
        dstart_x_delta_z = diff_start[0] * deltas_1[1] - diff_start[1] * deltas_1[0]
        if np.abs(dstart_x_delta_z) > tol:
            return None

        # For dimensions with an incline, the vector between segment start points should
        # be parallel to the segments. Since the masks are equal, we can use any of
        # them. For dimensions with no incline, the start coordinates should be the
        # same.
        if not np.allclose(start_1[~mask_1], start_2[~mask_1], tol):
            return None

        # We have overlapping lines! finally check if segments are overlapping.

        # Since everything is parallel, it suffices to work with a single coordinate
        s_1 = start_1[mask_1][0]
        e_1 = end_1[mask_1][0]
        s_2 = start_2[mask_1][0]
        e_2 = end_2[mask_1][0]

        max_1 = max(s_1, e_1)
        min_1 = min(s_1, e_1)
        max_2 = max(s_2, e_2)
        min_2 = min(s_2, e_2)

        # Rule out case with non-overlapping segments
        if max_1 < min_2:
            return None
        elif max_2 < min_1:
            return None

        # The lines are overlapping, we need to find their common line
        lines = np.array([s_1, e_1, s_2, e_2])
        sort_ind = np.argsort(lines)

        # The overlap will be between the middle two points in the sorted list
        target = sort_ind[1:3]

        # Array of the full coordinates - same order as lines
        lines_full = np.vstack((start_1, end_1, start_2, end_2)).transpose()
        # Our segment consists of the second and third column. We're done!
        return lines_full[:, target]

    # or we are looking for a point intersection
    else:
        # Solve 2x2 system by Cramer's rule

        discr = deltas_1[in_discr[0]] * (-deltas_2[in_discr[1]]) - deltas_1[
            in_discr[1]
        ] * (-deltas_2[in_discr[0]])
        t_1 = (
            (start_2[in_discr[0]] - start_1[in_discr[0]]) * (-deltas_2[in_discr[1]])
            - (start_2[in_discr[1]] - start_1[in_discr[1]]) * (-deltas_2[in_discr[0]])
        ) / discr

        t_2 = (
            deltas_1[in_discr[0]] * (start_2[in_discr[1]] - start_1[in_discr[1]])
            - deltas_1[in_discr[1]] * (start_2[in_discr[0]] - start_1[in_discr[0]])
        ) / discr

        # Check that we are on the line segment
        if t_1 < 0 or t_1 > 1 or t_2 < 0 or t_2 > 1:
            return None

        # Compute the z-coordinates of the intersection points
        z_1_isect = start_1[not_in_discr] + t_1 * deltas_1[not_in_discr]
        z_2_isect = start_2[not_in_discr] + t_2 * deltas_2[not_in_discr]

        if np.abs(z_1_isect - z_2_isect) < tol:
            vec = np.zeros(3)
            vec[in_discr] = start_1[in_discr] + t_1 * deltas_1[in_discr]
            vec[not_in_discr] = z_1_isect
            return vec.reshape((-1, 1))
        else:
            return None


def line_tessellation(
    p1: np.ndarray, p2: np.ndarray, l1: np.ndarray, l2: np.ndarray
) -> list[tuple[int, int, float]]:
    """Compute intersection of two line segment tessellations of a line.

    The function will identify partly overlapping line segments between l1 and
    l2, and compute their common length.

    Parameters:
        p1: ``shape=(3, n_p1)``

            Points in first tessellation.
        p2: ``shape=(3, n_p2)``

            Points in second tessellation.
        l1: ``shape=(2, n_tri_1)``

            Line segments in first tessellation, referring to indices in ``p2``.
        l2: ``shape= (2, n_tri_1)``

            Line segments in second tessellation, referring to indices in ``p2``.

    Raise:
        AssertionError: If ``porepy.intersections.segments_3d`` returns an unknown
            shape.

    Returns:
        List of tuples with each representing an overlap. The tuple consists of

        :obj:`int`:
            the index of the segment in the first tesselation.
        :obj:`int`:
            the index of the segment in the second tesselation.
        :obj:`float`:
            the common length of the two segments in the two tessellations.

    """
    # Loop over both set of lines, use segment intersection method to compute common
    # segments, thus areas.
    intersections: list[tuple[int, int, float]] = []
    for i in range(l1.shape[1]):
        start_1 = p1[:, l1[0, i]]
        end_1 = p1[:, l1[1, i]]
        for j in range(l2.shape[1]):
            start_2 = p2[:, l2[0, j]]
            end_2 = p2[:, l2[1, j]]
            X = segments_3d(start_1, end_1, start_2, end_2)
            if X is None:
                continue
            elif X.shape[1] == 1:  # Point intersection (zero measure)
                intersections.append((i, j, 0.0))
            elif X.shape[1] == 2:
                intersections.append((i, j, np.sqrt(np.sum((X[:, 0] - X[:, 1]) ** 2))))
            else:
                raise AssertionError()

    return intersections
