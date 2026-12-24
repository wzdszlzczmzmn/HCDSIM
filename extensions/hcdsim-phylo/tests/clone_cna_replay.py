"""Replay a clone-cna run from its saved tree, bins, matrices and edge changes."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hcdsim_phylo.tree.clone_tree import iter_nodes
from hcdsim_phylo.tree.io import load_tree_from_newick


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def _decode_change(haplotype, kind, region, length, change, starts, ends, max_cn):
    chrom, coordinates = region.rsplit(":", 1)
    start, end = map(int, coordinates.split("-"))
    first, stop = starts[chrom, start], ends[chrom, end]
    assert first < stop and end - start + 1 == int(length) and kind
    side = {"maternal": 0, "paternal": 1}[haplotype]
    before, after = map(int, change.split("->"))
    assert 0 <= before <= max_cn and 0 <= after <= max_cn and after != before
    return first, stop, side, before, after


def _apply_change(cn, decoded, name):
    first, stop, side, before, after = decoded
    target = cn[first:stop, side]
    assert np.all(target == before), (name, first, stop, side, before)
    target[:] = after


def replay_run(directory: Path, max_cn: int | None = None) -> dict[str, int]:
    """Return clone, bin and change-row counts after deterministic edge replay."""
    if max_cn is None:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        max_cn = config["cna_state"]["max_cna_value"]
    tree = directory / "tree"
    profile = directory / "profile"
    root = load_tree_from_newick((tree / "clone_tree.newick").read_text(encoding="utf-8"))
    nodes = list(iter_nodes(root))
    names = [node.name for node in nodes]
    order = {name: i for i, name in enumerate(names)}
    parent = {node.name: node.parent.name for node in nodes[1:]}
    tree_header, *tree_rows = _read_csv(tree / "clone_nodes.csv")
    assert tree_header == ["node", "parent", "depth", "cell_no", "edge_length"]
    assert [(row[0], row[1], int(row[2])) for row in tree_rows] == [
        (node.name, parent.get(node.name, ""), node.depth) for node in nodes
    ]

    bins_header, *bin_rows = _read_csv(directory / "genome/bins.csv")
    assert bins_header == ["bin_id", "chromosome", "start", "end", "arm", "reference_heterozygous"]
    starts, ends, chromosome_ends = {}, {}, {}
    for i, (bin_id, chrom, start, end, _arm, _hetero) in enumerate(bin_rows):
        start, end = int(start), int(end)
        assert int(bin_id) == i and 1 <= start <= end
        assert start == chromosome_ends.get(chrom, 0) + 1
        assert start == 1 or bin_rows[i - 1][1] == chrom
        starts[chrom, start], ends[chrom, end] = i, i + 1
        chromosome_ends[chrom] = end

    normal = np.load(profile / "normal_cn.npy", allow_pickle=False)
    assert normal.shape == (len(bin_rows), 2) and normal.dtype == np.int32
    assert np.all(normal == 1)
    header, *changes = _read_csv(profile / "clone_changes.csv")
    assert header == ["Parent", "Child", "Haplotype", "Type", "Segment", "Length", "Change"]
    edges = defaultdict(list)
    last_child = 0
    for parent_name, child, haplotype, kind, region, length, change in changes:
        assert parent.get(child) == parent_name and order[child] >= last_child
        last_child = order[child]
        edges[child].append(_decode_change(haplotype, kind, region, length, change, starts, ends, max_cn))

    expected = {root.name: normal}
    for name in names[1:]:
        cn = expected[parent[name]].copy()
        for decoded in edges[name]:
            _apply_change(cn, decoded, name)
        assert np.all(cn.sum(axis=1, dtype=np.int64) <= max_cn), name
        expected[name] = cn

    header, *merged = _read_csv(profile / "clone_cna_profile.csv")
    assert header == ["Chromosome", "Start", "End", *names]
    matrices = []
    for label in ("maternal", "paternal"):
        header, *matrix = _read_csv(profile / f"clone_{label}_cna_matrix.csv")
        assert header == ["", *(f"{name}_{label}_cnas" for name in names)]
        matrices.append(matrix)
    for i, (bin_row, row, maternal, paternal) in enumerate(zip(bin_rows, merged, *matrices, strict=True)):
        _, chrom, start, end, *_ = bin_row
        assert row[:3] == [chrom, start, end]
        assert maternal[0] == paternal[0] == f"{chrom}:{start}-{end}"
        assert len(row) == len(names) + 3 and len(maternal) == len(paternal) == len(names) + 1
        for j, name in enumerate(names):
            m, p = expected[name][i]
            assert row[j + 3] == f"{m}|{p}", (name, i)
            assert maternal[j + 1] == str(m) and paternal[j + 1] == str(p), (name, i)
    return {"clones": len(nodes), "bins": len(bin_rows), "change_rows": len(changes)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    args = parser.parse_args()
    for run in args.directory:
        print(json.dumps({"directory": str(run), **replay_run(run)}))
