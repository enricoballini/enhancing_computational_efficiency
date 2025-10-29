from typing import Optional

import numpy as np
import scipy.sparse as sps
from typing_extensions import Literal

from . import mcolon
from . import intersections


def match_1d(
    new_g,
    old_g,
    tol: float,
    scaling: Optional[Literal["averaged", "integrated"]] = None,
) -> sps.csr_matrix:
    """Obtain mappings between the cells of non-matching 1D grids.

    The overlapping is identified as a sparse matrix which maps from cells in the old to
    the new grid.

    It is assumed that the two grids are aligned, with common start and endpoints.

    Parameters:
        new_g: Target grid for the mapping. Should have dimension 1.
        old_g: Original grid. Should have dimension 1.
        tol: Tolerance used to filter away false overlaps caused by
             numerical errors. Should be scaled relative to the cell size.
        scaling: ``default=None``.

            Control weights of the returned matrix, see return values for specification.

    Returns:
        Mapping from the cells in the old to the new grid.

        The values in the matrix depend on the parameter ``scaling``.

        If set to 'averaged', a mapping fit for intensive quantities (e.g., pressure) is
        returned (all rows sum to unity).

        If set to 'integrated', the matrix is a mapping for extensive quantities (column
        sum is 1).

        If None, the matrix elements are 1 for cell-pairs (new and old grid) that
        overlap. Overlaps with areas less than the parameter ``tol`` will be ignored.

    """
    # Cell-node relation between grids - we know there are two nodes per cell
    cell_nodes_new = new_g.cell_nodes()
    cell_nodes_old = old_g.cell_nodes()
    nodes_new = mcolon.mcolon(cell_nodes_new.indptr[0:-1], cell_nodes_new.indptr[1:])
    nodes_old = mcolon.mcolon(cell_nodes_old.indptr[0:-1], cell_nodes_old.indptr[1:])

    # Reshape so that the nodes of cells are stored column-wise
    lines_new = cell_nodes_new.indices[nodes_new].reshape((2, -1), order="F")
    lines_old = cell_nodes_old.indices[nodes_old].reshape((2, -1), order="F")

    p_new = new_g.nodes
    p_old = old_g.nodes

    # Compute the intersection between the two tessellations. intersect is a list, every
    # list member is a tuple with overlapping cells in grid 1 and 2, and their common
    # area.
    intersect = intersections.line_tessellation(p_new, p_old, lines_new, lines_old)

    num = len(intersect)
    new_g_ind = np.zeros(num, dtype=int)
    old_g_ind = np.zeros(num, dtype=int)
    weights = np.zeros(num)

    for ind, i in enumerate(intersect):
        new_g_ind[ind] = i[0]
        old_g_ind[ind] = i[1]
        weights[ind] = i[2]

    # The weights as computed from the intersection algorithm gives the volumes of the
    # intersected cells. Depending on the specified scaling, the weights should be
    # modified.
    if scaling == "averaged":
        weights /= new_g.cell_volumes[new_g_ind]
    elif scaling == "integrated":
        weights /= old_g.cell_volumes[old_g_ind]
    elif scaling is None:
        mask = weights > tol
        new_g_ind = new_g_ind[mask]
        old_g_ind = old_g_ind[mask]
        weights = np.ones_like(new_g_ind)

    return sps.coo_matrix(
        (weights, (new_g_ind, old_g_ind)), shape=(new_g.num_cells, old_g.num_cells)
    ).tocsr()
