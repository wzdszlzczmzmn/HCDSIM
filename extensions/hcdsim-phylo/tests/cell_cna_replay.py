"""Independently replay saved edge rows against all in-memory full-tree states."""

import numpy as np
from clone_cna_replay import _apply_change, _decode_change


def replay_full_tree(root, layout, clone_states, cell_states, max_cn):
    starts, ends, chromosome_ends = {}, {}, {}
    for i, entry in enumerate(layout.bins):
        chrom = entry.chromosome
        assert entry.bin_id == i and 1 <= entry.start <= entry.end
        assert entry.start == chromosome_ends.get(chrom, 0) + 1
        assert entry.start == 1 or layout.bins[i - 1].chromosome == chrom
        starts[chrom, entry.start], ends[chrom, entry.end] = i, i + 1
        chromosome_ends[chrom] = entry.end

    assert not clone_states.keys() & cell_states.keys()
    normal = np.ones((layout.n_bins, 2), dtype=np.int32)
    assert clone_states[root.id].changes == [] and clone_states[root.id].cna_status is None
    np.testing.assert_array_equal(clone_states[root.id].cn, normal)
    # Hold only the replays needed by pending descendants; the production states stay intact.
    pending = [(root, normal)]
    seen_clones = {root.id}
    seen_cells = set()
    change_rows = 0
    while pending:
        parent, expected = pending.pop()
        for child in reversed(parent.children):
            state = clone_states[child.id] if child.node_type == "clone_founder" else cell_states[child.id]
            seen = seen_clones if child.node_type == "clone_founder" else seen_cells
            assert child.parent is parent and child.id not in seen
            seen.add(child.id)
            assert state.cn.shape == normal.shape and state.cn.dtype == np.int32
            if child.node_type != "clone_founder" and (
                parent.node_type == "clone_founder" or child.clone_id == root.id
            ):
                assert not state.changes
            cn = expected.copy()
            for parent_name, child_name, *fields in state.changes:
                assert (parent_name, child_name) == (parent.name, child.name)
                _apply_change(cn, _decode_change(*fields, starts, ends, max_cn), child.name)
            assert np.all(cn.sum(axis=1, dtype=np.int64) <= max_cn), child.name
            np.testing.assert_array_equal(state.cn, cn, err_msg=child.name)
            change_rows += len(state.changes)
            if child.children:
                pending.append((child, cn))
    assert seen_clones == clone_states.keys() and seen_cells == cell_states.keys()
    return {"founders": len(seen_clones), "local_nodes": len(seen_cells), "change_rows": change_rows}
