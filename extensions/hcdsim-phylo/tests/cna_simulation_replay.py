"""Validate a complete simulate run using its persisted files and no CNA functions."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from functools import lru_cache
from itertools import combinations, groupby
from pathlib import Path
from time import perf_counter

import numpy as np
from clone_cna_replay import _apply_change, _decode_change, _read_csv

_TOKEN = re.compile(r"\s+|'(?:''|[^'])*'|[^\s'(),:;\[\]]+|.")
_CHANGE_HEADER = ["Parent", "Child", "Haplotype", "Type", "Segment", "Length", "Change"]


def _topology(path):
    # The emitted Newick subset has named nodes and no lengths or comments.
    tokens = [token for token in _TOKEN.findall(path.read_bytes().decode("utf-8")) if not token.isspace()]
    assert tokens.pop() == ";"
    groups = [[]]
    edges = {}
    children = ()
    needs_node = True
    for token in tokens:
        if needs_node and token == "(" and not children:
            groups.append([])
        elif needs_node and token not in {"(", ")", ",", ":", ";", "[", "]", "'"}:
            name = token[1:-1].replace("''", "'") if token.startswith("'") else token
            assert name and name not in edges
            edges[name] = children
            groups[-1].append(name)
            children = ()
            needs_node = False
        else:
            assert not needs_node and len(groups) > 1
            assert token in {",", ")"}
            if token == ")":
                children = tuple(groups.pop())
            needs_node = True
    assert not needs_node and groups == [["normal"]]
    return edges


def _bfs(edges):
    order = []
    pending = deque([("normal", "", 0)])
    while pending:
        name, parent, depth = pending.popleft()
        order.append((name, parent, depth))
        pending.extend((child, name, depth + 1) for child in edges[name])
    assert len(order) == len(edges)
    return order


def _read_trees(directory):
    tree = directory / "tree"
    clones = _topology(tree / "clone_tree.newick")
    full = _topology(tree / "full_tree.newick")
    clone_order, full_order = _bfs(clones), _bfs(full)
    header, *clone_rows = _read_csv(tree / "clone_nodes.csv")
    assert header == ["node", "parent", "depth", "cell_no", "edge_length"]
    quotas = {}
    for (name, parent, depth), row in zip(clone_order, clone_rows, strict=True):
        assert row[:3] == [name, parent, str(depth)] and row[4] == ""
        quotas[name] = int(row[3])
        assert quotas[name] > 0

    header, *full_rows = _read_csv(tree / "full_tree_nodes.csv")
    assert header == [
        "node_id", "node_name", "parent_id", "node_type", "clone_id", "clone_name",
        "depth", "cell_no", "interval_start", "interval_end", "edge_length",
    ]
    by_name = {row[1]: row for row in full_rows}
    ids = [int(row[0]) for row in full_rows]
    assert ids == sorted(set(ids)) and ids[0] >= 0
    assert len(by_name) == len(full_rows) and by_name.keys() == full.keys()
    observed = []
    counts = Counter()
    for name, parent, depth in full_order:
        node_id, _, parent_id, role, clone_id, owner, d, quota, low, high, length = by_name[name]
        assert parent_id == (by_name[parent][0] if parent else "")
        assert d == str(depth) and length == "" and 0 <= float(low) <= float(high) <= 1
        assert owner in clones and clone_id == by_name[owner][0]
        if name in clones:
            assert (role, node_id, quota, owner) == ("clone_founder", clone_id, str(quotas[name]), name)
            assert full[name][:-1] == clones[name]
            local = full[name][-1]
            assert local not in clones and by_name[local][5] == name
            assert list(map(float, by_name[local][8:10])) == [0, 1]
        else:
            assert parent and by_name[parent][5] == owner and quota == "0"
            if full[name]:
                assert role == "cell_ancestor" and len(full[name]) >= 2
                boundary = float(low)
                for child in full[name]:
                    child_low, child_high = map(float, by_name[child][8:10])
                    assert child_low == boundary
                    boundary = child_high
                assert boundary == float(high)
            else:
                assert role == "observed_cell"
                observed.append([node_id, name, clone_id, owner])
                counts[owner] += 1
    assert quotas == counts
    names = [name for name, _, _ in full_order if name in clones]
    assert names == [name for name, _, _ in clone_order]
    assert len(names) >= 2
    header, *observed_rows = _read_csv(tree / "observed_cells.csv")
    assert header == ["cell_id", "cell_name", "clone_id", "clone_name"]
    assert observed_rows == sorted(observed, key=lambda row: int(row[0]))
    return full_order, by_name, names, [row[1] for row in observed_rows]


def _read_bins(directory):
    header, *rows = _read_csv(directory / "genome/bins.csv")
    assert header == ["bin_id", "chromosome", "start", "end", "arm", "reference_heterozygous"]
    bins, starts, ends, chromosome_ends = [], {}, {}, {}
    for i, (bin_id, chrom, first, last, arm, hetero) in enumerate(rows):
        start, end = int(first), int(last)
        assert int(bin_id) == i and 1 <= start <= end and arm in {"p", "q"} and hetero in {"0", "1"}
        assert start == chromosome_ends.get(chrom, 0) + 1
        assert start == 1 or bins[-1][0] == chrom
        starts[chrom, start], ends[chrom, end] = i, i + 1
        chromosome_ends[chrom] = end
        bins.append((chrom, start, end))
    return bins, starts, ends


def _replay_changes(directory, full_order, nodes, normal, starts, ends, limit):
    header, *rows = _read_csv(directory / "truth/full_tree_changes.csv")
    assert header == _CHANGE_HEADER
    clone_rows, cell_rows = [], []
    order = {name: index for index, (name, _, _) in enumerate(full_order)}
    by_edge = defaultdict(list)
    last = 0
    for row in rows:
        parent, child, *fields = row
        index = order[child]
        assert index >= last and index > 0 and full_order[index][1] == parent
        last = index
        if nodes[child][3] == "clone_founder":
            clone_rows.append(row)
        else:
            assert nodes[child][5] != "normal" and nodes[parent][3] == "cell_ancestor"
            cell_rows.append(row)
        by_edge[child].append(_decode_change(*fields, starts, ends, limit))

    for prefix, expected in (("clone", clone_rows), ("cell", cell_rows)):
        header, *actual = _read_csv(directory / f"profile/{prefix}_changes.csv")
        assert header == _CHANGE_HEADER and actual == expected
    assert Counter(map(tuple, rows)) == Counter(map(tuple, clone_rows)) + Counter(map(tuple, cell_rows))

    states = np.empty((len(full_order), *normal.shape), dtype=np.int32)
    states[0] = normal
    for index, (name, parent, _) in enumerate(full_order[1:], start=1):
        cn = states[index]
        cn[:] = states[order[parent]]
        for decoded in by_edge.pop(name, []):
            _apply_change(cn, decoded, name)
        # The bound applies to the complete edge, after both haplotype rows.
        assert np.all(cn.sum(axis=1, dtype=np.int64) <= limit), name
    assert not by_edge
    return states, order, len(rows)


@lru_cache(maxsize=1024)
def _cn_strings(maternal, paternal):
    return f"{maternal}|{paternal}", str(maternal), str(paternal)


def _compare_matrices(profile, prefix, names, states, order, bins):
    filenames = [
        f"{prefix}_cna_profile.csv", f"{prefix}_maternal_cna_matrix.csv", f"{prefix}_paternal_cna_matrix.csv",
    ]
    indices = [order[name] for name in names]
    with ExitStack() as stack:
        combined, maternal, paternal = [
            csv.reader(stack.enter_context((profile / filename).open(encoding="utf-8", newline="")))
            for filename in filenames
        ]
        assert next(combined) == ["Chromosome", "Start", "End", *names]
        if prefix == "clone":
            assert next(maternal) == ["", *(f"{name}_maternal_cnas" for name in names)]
            assert next(paternal) == ["", *(f"{name}_paternal_cnas" for name in names)]
        else:
            assert next(maternal) == next(paternal) == ["", *names]
        for i, (coordinates, joint, mat, pat) in enumerate(zip(bins, combined, maternal, paternal, strict=True)):
            chrom, start, end = coordinates
            assert joint[:3] == [chrom, str(start), str(end)]
            assert mat[0] == pat[0] == f"{chrom}:{start}-{end}"
            expected = states[indices, i].tolist()
            for m_p, a, b, (m, p) in zip(joint[3:], mat[1:], pat[1:], expected, strict=True):
                assert (m_p, a, b) == _cn_strings(m, p), (prefix, i)


def _compare_ancestors(directory, config, metadata, nodes, order, states, bins):
    truth = directory / "truth"
    names = [name for name in order if nodes[name][3] == "cell_ancestor"]
    enabled = config["write_ancestor_cn"]
    assert metadata["ancestor_cn_requested"] == metadata["ancestor_cn_written"] == enabled
    array_path, map_path = truth / "ancestor_cn.npy", truth / "ancestor_nodes.csv"
    assert array_path.is_file() == map_path.is_file() == enabled
    if enabled:
        header, *rows = _read_csv(map_path)
        assert header == ["array_index", "node_id", "node_name", "clone_id"]
        assert rows == [[str(i), nodes[name][0], name, nodes[name][4]] for i, name in enumerate(names)]
        array = np.load(array_path, mmap_mode="r", allow_pickle=False)
        try:
            assert array.dtype == np.int32 and array.shape == (len(names), len(bins), 2)
            assert metadata["ancestor_cn_shape"] == list(array.shape)
            for i, name in enumerate(names):
                np.testing.assert_array_equal(array[i], states[order[name]], err_msg=name)
        finally:
            # No mapped views survive this comparison.
            del array
    else:
        assert metadata["ancestor_cn_shape"] is None
    return len(names)


def _compare_mirrors(directory, clones, states, order, bins, config, metadata):
    header, *actual = _read_csv(directory / "profile/mirrored_subclonal_cnas.csv")
    assert header == ["Chromosome", "Start", "End", "Clone1", "Clone2", "Clone1_CNA", "Clone2_CNA"]
    expected = []
    for left, right in combinations(clones, 2):
        a, b = states[order[left]], states[order[right]]
        keys = (
            (chrom, m, p) if m != p and (m, p) == (y, x) else None
            for (chrom, _, _), (m, p), (x, y) in zip(bins, a.tolist(), b.tolist(), strict=True)
        )
        for key, run in groupby(zip(bins, keys, strict=True), key=lambda item: item[1]):
            if key is None:
                continue
            chrom, m, p = key
            start = end = None
            for (_, next_start, next_end), _ in run:
                if start is None:
                    start = next_start
                else:
                    assert next_start == end + 1
                end = next_end
            expected.append([chrom, str(start), str(end), left, right, f"{m}|{p}", f"{p}|{m}"])
    assert actual == sorted(expected, key=lambda row: (row[0], row[3], row[4], int(row[1])))
    score = len({tuple(row[:3]) for row in actual})
    assert metadata["mirrored_rows"] == len(actual) and metadata["unique_mirrored_regions"] == score
    rounds = metadata["rounds"]
    retry = config["mirror_retry"]
    assert metadata["mirror_retry"] == retry
    limit = 4 if retry else 1
    assert metadata["max_cna_rounds"] == limit and metadata["mirror_threshold"] == 3
    assert len(rounds) == metadata["completed_rounds"] == metadata["accepted_round"] <= limit
    assert [r["round"] for r in rounds] == list(range(1, len(rounds) + 1))
    assert all(0 <= r["unique_mirror_regions"] < 3 for r in rounds[:-1])
    assert rounds[-1]["unique_mirror_regions"] == score
    if not retry:
        assert len(rounds) == 1 and metadata["acceptance_reason"] == "retry_disabled"
    elif score >= 3:
        assert metadata["acceptance_reason"] == "threshold_reached"
    else:
        assert len(rounds) == 4 and metadata["acceptance_reason"] == "max_rounds_reached"
    return score


def replay_simulation(directory: Path) -> dict[str, int]:
    """Recover every node CN from normal and verify the saved truth and profiles."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    full_order, nodes, clones, observed = _read_trees(directory)
    bins, starts, ends = _read_bins(directory)
    profile = directory / "profile"
    normal = np.load(profile / "normal_cn.npy", allow_pickle=False)
    assert normal.shape == (len(bins), 2) and normal.dtype == np.int32 and np.all(normal == 1)
    states, order, changes = _replay_changes(
        directory, full_order, nodes, normal, starts, ends, config["cna_state"]["max_cna_value"],
    )
    _compare_matrices(profile, "clone", clones, states, order, bins)
    _compare_matrices(profile, "cell", observed, states, order, bins)
    ancestors = _compare_ancestors(directory, config, metadata, nodes, order, states, bins)
    score = _compare_mirrors(directory, clones, states, order, bins, config, metadata)
    assert len(full_order) == len(clones) + ancestors + len(observed)
    assert metadata["full_tree_node_no"] == len(full_order)
    assert metadata["observed_cell_no"] == len(observed) and metadata["cell_ancestor_node_no"] == ancestors
    return {
        "founders": len(clones), "ancestors": ancestors, "observed": len(observed), "bins": len(bins),
        "change_rows": changes, "unique_mirror_regions": score,
        "ancestors_compared": ancestors if config["write_ancestor_cn"] else 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    summary = replay_simulation(args.directory)
    print(json.dumps({**summary, "replay_seconds": perf_counter() - started}))
