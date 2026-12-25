"""Cell CSV formats adapted from HCDSIM src/hcdsim/main.py:1901–1943.

Source revision: c0925e771d9075837b9521670b132e61d63071aa.
See the package LICENSE for the original copyright and permission notice.
"""

import csv
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from .cell_evolution import CellCNAState
from .clone_evolution import COORDINATE_COLUMNS
from .clone_profile import CHANGE_COLUMNS, _write_cn_matrices
from .genome.layout import GenomeLayout
from .tree.clone_tree import TreeNode


def _validate_observed_columns(observed: Sequence[TreeNode]) -> None:
    names = set(COORDINATE_COLUMNS)
    for node in observed:
        if not node.name or node.name in names:
            raise ValueError(f"Invalid or conflicting cell CNA matrix column {node.name!r}")
        names.add(node.name)


def write_cell_profiles(
    directory: Path, layout: GenomeLayout, observed: Sequence[TreeNode],
    local_nodes: Sequence[TreeNode], states: dict[int, CellCNAState],
) -> dict[str, str]:
    """Write observed matrices in cell-table order and local changes in BFS order."""
    files = {
        "cell_cna_profile": directory / "cell_cna_profile.csv",
        "cell_maternal_cna_matrix": directory / "cell_maternal_cna_matrix.csv",
        "cell_paternal_cna_matrix": directory / "cell_paternal_cna_matrix.csv",
        "cell_changes": directory / "cell_changes.csv",
    }
    with ExitStack() as stack:
        combined, maternal, paternal, changes = [
            csv.writer(stack.enter_context(path.open("x", encoding="utf-8", newline="")))
            for path in files.values()
        ]
        _write_cn_matrices(layout, observed, states, combined, maternal, paternal, clone_columns=False)
        changes.writerow(CHANGE_COLUMNS)
        for node in local_nodes:
            changes.writerows(states[node.id].changes)
    return {key: str(path) for key, path in files.items()}
