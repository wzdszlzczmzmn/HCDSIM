"""Persist full-tree edge records and local ancestor copy numbers."""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .cell_evolution import CellCNAState
from .clone_evolution import CloneCNAState
from .clone_profile import CHANGE_COLUMNS
from .tree.clone_tree import TreeNode


def write_full_tree_changes(
    path: Path, nodes: Sequence[TreeNode],
    clone_states: dict[int, CloneCNAState], cell_states: dict[int, CellCNAState],
) -> None:
    """Write direct incoming-edge changes, in full-tree BFS order."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CHANGE_COLUMNS)
        for node in nodes[1:]:
            states = clone_states if node.node_type == "clone_founder" else cell_states
            writer.writerows(states[node.id].changes)


def write_ancestor_cn(
    array_path: Path, nodes_path: Path, ancestors: Sequence[TreeNode],
    states: dict[int, CellCNAState], n_bins: int,
) -> tuple[int, int, int]:
    """Stream a standard C-order NPY and its BFS mapping under exclusive creation."""
    shape = (len(ancestors), n_bins, 2)
    dtype = np.dtype(np.int32)
    with (
        array_path.open("xb") as array_file,
        nodes_path.open("x", encoding="utf-8", newline="") as nodes_file,
    ):
        np.lib.format.write_array_header_1_0(array_file, {
            "descr": dtype.str, "fortran_order": False, "shape": shape,
        })
        writer = csv.writer(nodes_file)
        writer.writerow(("array_index", "node_id", "node_name", "clone_id"))
        for index, node in enumerate(ancestors):
            cn = states[node.id].cn
            if cn.shape != (n_bins, 2) or cn.dtype != dtype:
                raise ValueError(f"Invalid CN shape or dtype for ancestor {node.name!r}")
            cn.tofile(array_file)
            writer.writerow((index, node.id, node.name, node.clone_id))
    return shape
