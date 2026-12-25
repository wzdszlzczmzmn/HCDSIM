"""Clone CSV formats adapted from HCDSIM src/hcdsim/main.py:1771–1899.

Source revision: c0925e771d9075837b9521670b132e61d63071aa.
See the package LICENSE for the original copyright and permission notice.
"""

import csv
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .clone_evolution import COORDINATE_COLUMNS, CloneCNAState
from .genome.layout import GenomeLayout
from .tree.clone_tree import TreeNode

CHANGE_COLUMNS = ("Parent", "Child", "Haplotype", "Type", "Segment", "Length", "Change")
MIRROR_COLUMNS = (*COORDINATE_COLUMNS, "Clone1", "Clone2", "Clone1_CNA", "Clone2_CNA")
MirrorRow = tuple[str, int, int, str, str, str, str]


def _write_cn_matrices(
    layout: GenomeLayout, nodes: Sequence[TreeNode], states: dict[int, CloneCNAState],
    combined, maternal, paternal, *, clone_columns: bool,
) -> None:
    names = [node.name for node in nodes]
    matrices = [states[node.id].cn for node in nodes]
    combined.writerow((*COORDINATE_COLUMNS, *names))
    if clone_columns:
        maternal.writerow(("", *(f"{name}_maternal_cnas" for name in names)))
        paternal.writerow(("", *(f"{name}_paternal_cnas" for name in names)))
    else:
        maternal.writerow(("", *names))
        paternal.writerow(("", *names))
    for record in layout.bins:
        row = [cn[record.bin_id] for cn in matrices]
        interval = f"{record.chromosome}:{record.start}-{record.end}"
        combined.writerow((record.chromosome, record.start, record.end, *(f"{m}|{p}" for m, p in row)))
        maternal.writerow((interval, *(m for m, _ in row)))
        paternal.writerow((interval, *(p for _, p in row)))


def find_mirrored_clones(
    layout: GenomeLayout, nodes: Sequence[TreeNode], states: dict[int, CloneCNAState],
) -> list[MirrorRow]:
    """Find and merge matching bins for each pair oriented by BFS column order."""
    merged: list[MirrorRow] = []
    for i, left in enumerate(nodes):
        lm, lp = states[left.id].cn.T
        asymmetric = lm != lp
        if not asymmetric.any():
            continue
        for right in nodes[i + 1:]:
            rm, rp = states[right.id].cn.T
            matches = np.flatnonzero(asymmetric & (lm == rp) & (lp == rm))
            if matches.size == 0:
                continue
            # Consecutive matching bins also have to share coordinates and states.
            first = last = int(matches[0])
            for hit in matches[1:]:
                index = int(hit)
                previous, current = layout.bins[last], layout.bins[index]
                if (previous.chromosome != current.chromosome or previous.end + 1 != current.start
                        or lm[last] != lm[index] or lp[last] != lp[index]):
                    start = layout.bins[first]
                    merged.append((start.chromosome, start.start, previous.end, left.name, right.name,
                                   f"{lm[first]}|{lp[first]}", f"{lp[first]}|{lm[first]}"))
                    first = index
                last = index
            start = layout.bins[first]
            merged.append((start.chromosome, start.start, layout.bins[last].end, left.name, right.name,
                           f"{lm[first]}|{lp[first]}", f"{lp[first]}|{lm[first]}"))
    merged.sort(key=lambda row: (row[0], row[3], row[4], row[1]))
    return merged


def write_clone_profiles(
    directory: Path, layout: GenomeLayout, nodes: Sequence[TreeNode],
    states: dict[int, CloneCNAState], mirrors: Sequence[MirrorRow],
) -> dict[str, str]:
    """Write the three CN matrices and the two record tables for one round."""
    files = {
        "clone_cna_profile": directory / "clone_cna_profile.csv",
        "clone_maternal_cna_matrix": directory / "clone_maternal_cna_matrix.csv",
        "clone_paternal_cna_matrix": directory / "clone_paternal_cna_matrix.csv",
        "clone_changes": directory / "clone_changes.csv",
        "mirrored_subclonal_cnas": directory / "mirrored_subclonal_cnas.csv",
    }
    with ExitStack() as stack:
        combined, maternal, paternal, changes, mirror = [
            csv.writer(stack.enter_context(path.open("x", encoding="utf-8", newline="")))
            for path in files.values()
        ]
        _write_cn_matrices(layout, nodes, states, combined, maternal, paternal, clone_columns=True)
        changes.writerow(CHANGE_COLUMNS)
        for node in nodes:
            changes.writerows(states[node.id].changes)
        mirror.writerow(MIRROR_COLUMNS)
        mirror.writerows(mirrors)
    return {key: str(path) for key, path in files.items()}
