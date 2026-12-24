import random
from collections import deque
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo.config import CNAEventConfig, CNAStateConfig
from hcdsim_phylo.events import (
    empty_cna_status,
    initialize_wgd,
    is_wgd_lineage,
    next_event_id,
    simulate_cell_cnas,
    simulate_ordinary_clone_cnas,
    simulate_post_wgd_clone_cnas,
)
from hcdsim_phylo.genome import (
    Bin,
    Chromosome,
    GenomeLayout,
    initialize_normal_cn,
    validate_cn_state,
)


class Draws:
    """Assert the exact order of original random operations for controlled scenarios."""

    def __init__(self, *steps):
        self.steps = deque(steps)
        self.calls = []

    def _take(self, name, *args):
        self.calls.append((name, *args))
        assert self.steps, f"Unexpected {name} draw"
        wanted, value = self.steps.popleft()
        assert name == wanted
        return value

    def binomial(self, n, p):
        assert n == 1
        return self._take("coin", p)

    def geometric(self, p):
        return self._take("geo", p)

    def poisson(self, mean):
        return self._take("poisson", mean)

    def choice(self, options, *, p=None, size=None, replace=True):
        if size is not None:
            assert not replace
            value = self._take("chromosomes", options, size)
            assert len(value) == size == len(set(value))
            return value
        if p is not None:
            return self._take("component", options, tuple(p))
        return self._take("side", tuple(options))

    def shuffle(self, order):
        desired = self._take("shuffle", tuple(order))
        if desired is not None:
            assert sorted(order) == sorted(desired)
            order[:] = desired

    def done(self):
        assert not self.steps


def span(length):
    return ("component", 0), ("poisson", length)


def genome(*specs):
    bins, chroms = [], []
    for name, length, centromere in specs:
        start_bin = len(bins)
        for start in range(1, length + 1, 10):
            end = min(start + 9, length)
            arm = "p" if start + end < 2 * centromere else "q"
            bins.append(Bin(len(bins), name, start, end, arm))
        chroms.append(Chromosome(name, length, centromere, "user", start_bin, len(bins)))
    return GenomeLayout(tuple(chroms), tuple(bins))


@pytest.fixture
def layout():
    return genome(("A", 35, 15), ("B", 21, 1), ("C", 1, 1))


def config(**changes):
    return CNAEventConfig.model_validate({
        "chrom_cna_no": 0, "loh_cna_no": 0, "weights": [1], "lambdas": [0], **changes,
    })


def reference(layout, *indices):
    result = np.zeros(layout.n_bins, dtype=np.bool_)
    result[list(indices)] = True
    result.setflags(write=False)
    return result


def replay(layout, before, rows, names):
    """Parse physical intervals independently of the event code."""
    result = before.copy()
    for parent, child, side, _, segment, length, values in rows:
        assert (parent, child) == names and all(isinstance(x, str) for x in (length, values))
        chrom, bounds = segment.rsplit(":", 1)
        left, right = map(int, bounds.split("-"))
        assert int(length) == right - left + 1
        covered = [b for b in layout.bins if b.chromosome == chrom and left <= b.start <= b.end <= right]
        assert covered and covered[0].start == left and covered[-1].end == right
        assert sum(b.end - b.start + 1 for b in covered) == int(length)
        column = {"maternal": 0, "paternal": 1}[side]
        old, new = map(int, values.split("->"))
        assert old != new
        for b in covered:
            assert result[b.bin_id, column] == old
            result[b.bin_id, column] = new
    return result


def test_shallow_reserves_arm_loh_and_fragments_then_executes_in_bin_order(layout):
    before = initialize_normal_cn(layout.n_bins)
    hetero = reference(layout, 1, 4)
    rng = Draws(
        ("chromosomes", [0, 1]), ("coin", 1), ("coin", 1), ("coin", 1), ("coin", 1),
        ("shuffle", None), ("shuffle", None), *span(1),
        ("shuffle", None), *span(2), ("shuffle", None), *span(1),
        ("coin", 1), *span(6), ("coin", 1), *span(1),
        ("coin", 1), ("coin", 0), ("geo", 2),  # Arm p on A.
        ("coin", 1),                         # CNL, retain maternal.
        ("geo", 4), ("coin", 0),             # CNG, retain paternal.
        ("coin", 1), ("coin", 1),             # Double loss, including the short tail of B.
        ("coin", 0), ("geo", 1), ("coin", 0), ("geo", 1),  # No change on C.
    )
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, hetero, config(chrom_cna_no=2, loh_cna_no=3), CNAStateConfig(), rng,
        identities=("normal", "clone"),
    )
    rng.done()
    assert tags == [
        ("chrom-arm-cna", 1, 1), ("cnl", 1, 3), ("cnn", 2, 4), ("cnn", 2, 4),
        ("cnn", 1, 5), ("cna", 2, 6), ("cna", 2, 6), ("cna", 1, 7),
    ]
    assert cn.tolist() == [[0, 2], [1, 0], [1, 1], [1, 1], [0, 4], [0, 0], [0, 0], [1, 1]]
    assert rows == [
        ["normal", "clone", "maternal", "ARM_DEL", "A:1-10", "10", "1->0"],
        ["normal", "clone", "paternal", "ARM_DUP", "A:1-10", "10", "1->2"],
        ["normal", "clone", "paternal", "CNL_LOH", "A:11-20", "10", "1->0"],
        ["normal", "clone", "maternal", "CNG_LOH", "B:1-10", "10", "1->0"],
        ["normal", "clone", "paternal", "CNG_LOH", "B:1-10", "10", "1->4"],
        ["normal", "clone", "maternal", "DEL", "B:11-21", "11", "1->0"],
        ["normal", "clone", "paternal", "DEL", "B:11-21", "11", "1->0"],
    ]
    assert np.array_equal(replay(layout, before, rows, ("normal", "clone")), cn)
    assert np.all(before == 1) and not np.shares_memory(before, cn)
    validate_cn_state(cn, layout.n_bins, 10)


def test_whole_chromosome_and_q_arm_use_distinct_record_types(layout):
    before = initialize_normal_cn(layout.n_bins)
    rng = Draws(
        ("chromosomes", [1, 0]), ("coin", 0), ("coin", 1), ("coin", 0),
        ("coin", 0), ("coin", 0),  # A p and C remain available and fail the ordinary probability.
        ("coin", 1), ("coin", 0), ("geo", 3),  # A q: ARM_DEL / ARM_DUP.
        ("coin", 0), ("geo", 6), ("coin", 0), ("geo", 9),  # B: WCD for both.
    )
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout, 1, 4), config(chrom_cna_no=2), CNAStateConfig(), rng,
        identities=("normal", "clone"),
    )
    rng.done()
    assert tags[:4] == [None, *([("chrom-arm-cna", 3, 2)] * 3)]
    assert tags[4:7] == [("whole-chrom-cna", 3, 1)] * 3
    assert [row[3:6] for row in rows] == [
        ["ARM_DEL", "A:11-35", "25"], ["ARM_DUP", "A:11-35", "25"],
        ["WCD", "B:1-21", "21"], ["WCD", "B:1-21", "21"],
    ]
    assert cn[4].tolist() == [6, 4]
    assert np.array_equal(replay(layout, before, rows, ("normal", "clone")), cn)


def test_deep_clone_skips_inherited_tags_and_rejects_entire_conflicts(layout):
    parent = initialize_normal_cn(layout.n_bins)
    parent[1] = (2, 1)
    inherited = [None, ("cna", 1, 5), None, ("cnn", 1, 7), None, None, None, None]
    original = inherited.copy()

    def child(rng):
        return simulate_ordinary_clone_cnas(
            layout, parent, reference(layout), config(chrom_cna_no=100), CNAStateConfig(), rng,
            identities=("parent", "child"), parent_status=inherited,
        )

    rng = Draws(
        ("coin", 1), *span(2), ("coin", 1), *span(2), ("coin", 1), *span(1),
        ("coin", 0), ("coin", 0), ("coin", 0),
        ("coin", 0), ("geo", 1), ("coin", 0), ("geo", 9),
    )
    cn, tags, rows = child(rng)
    rng.done()
    sibling, sibling_tags, sibling_rows = child(Draws(*([("coin", 0)] * 6)))
    assert inherited == original and sibling_tags == original and not sibling_rows
    assert tags == [*original[:4], ("cna", 1, 8), *original[5:]]
    assert cn[4].tolist() == [1, 2]
    assert rows == [["parent", "child", "paternal", "DUP", "B:1-10", "10", "1->2"]]
    assert np.array_equal(replay(layout, parent, rows, ("parent", "child")), cn)
    assert np.array_equal(sibling, parent) and not np.shares_memory(sibling, cn)
    assert tags is not inherited and sibling_tags is not inherited


def test_adjacent_identical_cn_changes_remain_separate():
    layout = genome(("A", 11, 6))
    before = initialize_normal_cn(2)
    rng = Draws(
        ("coin", 1), *span(1), ("coin", 1), *span(1),
        ("coin", 1), ("coin", 0), ("geo", 1),
        ("coin", 1), ("coin", 0), ("geo", 1),
    )
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout), config(), CNAStateConfig(), rng, identities=("normal", "clone"),
    )
    rng.done()
    assert tags == [("cna", 1, 1), ("cna", 1, 2)]
    assert [row[3:] for row in rows] == [
        ["DEL", "A:1-10", "10", "1->0"], ["DEL", "A:11-11", "1", "1->0"],
    ]
    assert np.array_equal(replay(layout, before, rows, ("normal", "clone")), cn)


def test_whole_chromosome_loss_keeps_wcl_even_with_reference_difference():
    layout = genome(("tiny", 1, 1))
    rng = Draws(("chromosomes", [0]), ("coin", 0), ("coin", 1), ("coin", 0), ("geo", 1))
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, initialize_normal_cn(1), reference(layout, 0), config(chrom_cna_no=1),
        CNAStateConfig(), rng, identities=("normal", "clone"),
    )
    rng.done()
    assert tags == [("whole-chrom-cna", 1, 1)] and cn.tolist() == [[0, 1]]
    assert rows == [["normal", "clone", "maternal", "WCL", "tiny:1-1", "1", "1->0"]]


def test_loh_candidates_retry_with_fresh_length_and_retain_homozygous_reservation(layout, caplog):
    before = initialize_normal_cn(layout.n_bins)
    occupied = [None, ("cna", 1, 4), *([("cna", 2, 6)] * 2), *([("cna", 3, 7)] * 3), ("cna", 1, 8)]
    # Only bin zero is a candidate, and its proposed span hits the next bin.
    rng = Draws(("shuffle", None), ("shuffle", None), *span(2), ("coin", 0))
    _, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout), config(loh_cna_no=1), CNAStateConfig(),
        rng, identities=("old", "new"), parent_status=occupied,
    )
    rng.done()
    assert tags == occupied and rows == []
    assert "cnn: 0/1" in caplog.text

    occupied[7] = None
    rng = Draws(("shuffle", None), ("shuffle", None), *span(2), *span(99), ("coin", 0))
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout), config(loh_cna_no=1), CNAStateConfig(),
        rng, identities=("old", "new"), parent_status=occupied,
    )
    rng.done()
    assert tags[0] is None and tags[7] == ("cnn", 1, 8)
    assert not rows and np.array_equal(cn, before)


@pytest.mark.parametrize(
    ("request_count", "draws", "expected", "kind"),
    [
        (3, [("coin", 0)], (0, 1), "CNL_LOH"),
        (3, [("coin", 1)], (1, 0), "CNL_LOH"),
        (1, [("geo", 1), ("coin", 1)], (2, 0), "CNN_LOH"),
        (1, [("geo", 2), ("coin", 0)], (0, 2), "CNN_LOH"),
        (1, [("geo", 30), ("coin", 1)], (10, 0), "CNG_LOH"),
    ],
)
def test_special_loh_directions_clip_and_record_order(request_count, draws, expected, kind):
    layout = genome(("tiny", 1, 1))
    before = initialize_normal_cn(1)
    rng = Draws(("shuffle", None), ("shuffle", None), *span(1), *draws)
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout, 0), config(loh_cna_no=request_count), CNAStateConfig(),
        rng, identities=("root", "clone"),
    )
    rng.done()
    assert tags == [("cnl" if request_count == 3 else "cnn", 1, 1)]
    assert cn.tolist() == [list(expected)]
    assert [row[2] for row in rows] == [s for s, value in zip(("maternal", "paternal"), expected, strict=True) if value != 1]
    assert all(row[3:6] == [kind, "tiny:1-1", "1"] for row in rows)
    assert np.array_equal(replay(layout, before, rows, ("root", "clone")), cn)


@pytest.mark.parametrize(
    ("draws", "expected", "kind"),
    [
        ([("coin", 0), ("geo", 1), ("coin", 1)], (1, 0), "CNL_LOH"),
        ([("coin", 0), ("geo", 2), ("coin", 1)], (2, 0), "CNN_LOH"),
        ([("coin", 1), ("coin", 0), ("geo", 5)], (0, 5), "CNG_LOH"),
        ([("coin", 0), ("geo", 14), ("coin", 0), ("geo", 3)], (10, 0), "CNG_LOH"),
        ([("coin", 0), ("geo", 2), ("coin", 0), ("geo", 3)], (2, 3), "DUP"),
        ([("coin", 0), ("geo", 1), ("coin", 0), ("geo", 1)], (1, 1), None),
    ],
)
def test_ordinary_absolute_cn_and_loh_classification(draws, expected, kind):
    layout = genome(("tiny", 1, 1))
    before = initialize_normal_cn(1)
    rng = Draws(("coin", 1), *span(1), *draws)
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout, 0), config(), CNAStateConfig(), rng, identities=("root", "clone"),
    )
    rng.done()
    assert cn.tolist() == [list(expected)] and tags == [("cna", 1, 1)]
    assert {row[3] for row in rows} == ({kind} if kind else set())
    assert np.array_equal(replay(layout, before, rows, ("root", "clone")), cn)


@pytest.mark.parametrize(("cap", "ploidy", "draws", "copies"), [
    (4, None, [("geo", 1)], 2), (10, None, [("geo", 12)], 5), (10, 7, [], 3), (10, 8, [], 4),
])
def test_initial_wgd_original_ploidy_and_two_rows_per_chromosome(layout, cap, ploidy, draws, copies):
    before = initialize_normal_cn(layout.n_bins)
    rng = Draws(*draws)
    cn, tags, rows = initialize_wgd(
        layout, before, config(wgd=True, max_ploidy=ploidy), CNAStateConfig(max_cna_value=cap),
        rng, identities=("root", "clone"),
    )
    rng.done()
    assert is_wgd_lineage(tags) and next_event_id(tags) == 1
    assert np.all(cn == copies) and tags == ["wgd"] * layout.n_bins
    assert [row[2] for row in rows] == ["maternal", "paternal"] * 3
    assert [row[4:6] for row in rows[::2]] == [["A:1-35", "35"], ["B:1-21", "21"], ["C:1-1", "1"]]
    assert np.array_equal(replay(layout, before, rows, ("root", "clone")), cn)


@pytest.mark.parametrize(("cap", "ploidy"), [(3, None), (8, 11), (10, 3)])
def test_incompatible_wgd_context_fails_before_drawing(cap, ploidy):
    layout = genome(("tiny", 1, 1))
    with pytest.raises(ValueError, match="Initial WGD"):
        initialize_wgd(
            layout, initialize_normal_cn(1), config(max_ploidy=ploidy),
            CNAStateConfig(max_cna_value=cap), Draws(), identities=("root", "clone"),
        )


def test_post_wgd_clone_draws_at_every_bin_and_updates_immediately(layout):
    parent = np.full((layout.n_bins, 2), 3, dtype=np.int32)
    inherited = ["wgd"] * layout.n_bins
    rng = Draws(
        ("coin", 1), *span(2), ("side", "both"), ("geo", 9), ("geo", 4),
        ("coin", 1), *span(2),  # Now blocked by the local update at bin 1.
        ("coin", 0), ("coin", 0),
        ("coin", 1), *span(1), ("side", "paternal"), ("geo", 4),
        ("coin", 0), ("coin", 0),
        ("coin", 1), *span(3), ("side", "maternal"), ("geo", 1),
    )
    cn, tags, rows = simulate_post_wgd_clone_cnas(
        layout, parent, inherited, config(), CNAStateConfig(max_cna_value=8), rng,
        identities=("parent", "clone"), probability=0.125,
    )
    rng.done()
    assert [call[1] for call in rng.calls if call[0] == "coin"] == [0.125] * layout.n_bins
    assert tags == [
        ("post-wgd-dup", 2, 1), ("post-wgd-dup", 2, 1), "wgd", "wgd",
        ("post-wgd-dup", 1, 2), "wgd", "wgd", ("post-wgd-dup", 1, 3),
    ]
    assert inherited == ["wgd"] * layout.n_bins and np.all(parent == 3)
    assert rows == [
        ["parent", "clone", "maternal", "DUP", "A:1-20", "20", "3->5"],
        ["parent", "clone", "paternal", "DUP", "B:1-10", "10", "3->5"],
        ["parent", "clone", "maternal", "DUP", "C:1-1", "1", "3->4"],
    ]
    assert np.array_equal(replay(layout, parent, rows, ("parent", "clone")), cn)


def test_post_wgd_saturation_occupies_region_and_child_cannot_reuse_it():
    layout = genome(("tiny", 11, 6))
    cn, tags, changes = simulate_post_wgd_clone_cnas(
        layout, np.full((2, 2), 2, dtype=np.int32), ["wgd", "wgd"], config(),
        CNAStateConfig(max_cna_value=4),
        Draws(("coin", 1), *span(1), ("side", "both"), ("geo", 7), ("geo", 9), ("coin", 0)),
        identities=("root", "clone"), probability=1,
    )
    assert tags == [("post-wgd-dup", 1, 1), "wgd"] and not changes
    next_cn, next_tags, changes = simulate_post_wgd_clone_cnas(
        layout, cn, tags, config(), CNAStateConfig(max_cna_value=4),
        Draws(("coin", 1), *span(2), ("coin", 0)), identities=("clone", "child"), probability=1,
    )
    assert np.array_equal(cn, next_cn) and next_tags == tags and not changes


def test_ordinary_cell_shuffles_and_draws_before_rejecting_its_own_tag(layout):
    parent = initialize_normal_cn(layout.n_bins)
    parent[3] = (2, 1)
    tags = empty_cna_status(layout.n_bins)
    tags[2] = ("cnl", 1, 7)
    rng = Draws(
        ("shuffle", [4, 0, 1, 5, 6, 7]), ("coin", 0),
        ("coin", 1), *span(2), ("coin", 0), ("geo", 1), ("coin", 0), ("geo", 6),
        ("coin", 1), *span(1), ("coin", 0), ("coin", 0), ("coin", 0),
    )
    cn, temporary, rows = simulate_cell_cnas(
        layout, parent, tags, reference(layout), config(), CNAStateConfig(), rng,
        identities=("clone", "a cell"), probability=0.02,
    )
    rng.done()
    assert temporary == [("cna", 2, 0), ("cna", 2, 0), None, None, None, None, None, None]
    assert [call for call in rng.calls if call[0] == "shuffle"] == [("shuffle", (0, 1, 4, 5, 6, 7))]
    assert rows == [["clone", "a cell", "paternal", "DUP", "A:1-20", "20", "1->2"]]
    assert np.array_equal(replay(layout, parent, rows, ("clone", "a cell")), cn)


def test_wgd_cell_uses_temporary_cna_labels_and_cannot_cross_clone_occupied_bin():
    layout = genome(("a", 21, 11))
    parent = np.array([[2, 2], [3, 2], [2, 2]], dtype=np.int32)
    tags = ["wgd", ("post-wgd-dup", 1, 1), "wgd"]
    rng = Draws(
        ("shuffle", None), ("coin", 1), *span(3),
        ("coin", 1), *span(3), ("side", "both"), ("geo", 2), ("geo", 5),
    )
    cn, temporary, rows = simulate_cell_cnas(
        layout, parent, tags, reference(layout, 2), config(), CNAStateConfig(max_cna_value=6), rng,
        identities=("wgd clone", "cell"), probability=0.01,
    )
    rng.done()
    assert temporary == [None, None, ("cna", 1, 0)]
    assert rows == [["wgd clone", "cell", "maternal", "DUP", "a:21-21", "1", "2->4"]]
    assert np.array_equal(replay(layout, parent, rows, ("wgd clone", "cell")), cn)


def test_exact_int32_limit_and_invalid_geometric_draw():
    layout = genome(("tiny", 1, 1))
    parent = np.full((1, 2), 2, dtype=np.int32)
    params = CNAStateConfig(max_cna_value=2**31 - 1)
    cn, _, _ = simulate_post_wgd_clone_cnas(
        layout, parent, ["wgd"], config(), params,
        Draws(("coin", 1), *span(1), ("side", "maternal"), ("geo", np.int64(2**63 - 1))),
        identities=("root", "clone"), probability=1,
    )
    assert cn.tolist() == [[2**31 - 3, 2]]
    validate_cn_state(cn, 1, params.max_cna_value)
    with pytest.raises(ValueError, match="integer range"):
        simulate_post_wgd_clone_cnas(
            layout, parent, ["wgd"], config(), params,
            Draws(("coin", 1), *span(1), ("side", "maternal"), ("geo", np.int64(-(2**63)))),
            identities=("root", "clone"), probability=1,
        )
    assert parent.tolist() == [[2, 2]]


def test_invalid_input_does_not_modify_parent_and_layout(layout):
    before = initialize_normal_cn(layout.n_bins)
    hetero = reference(layout)
    operation = simulate_ordinary_clone_cnas

    def simulate(ref=hetero, state=before, settings=None, status=None, coordinates=layout):
        return operation(coordinates, state, ref, settings or config(), CNAStateConfig(), Draws(),
                         identities=("root", "child"), parent_status=status)

    with pytest.raises(ValueError, match="chrom_cna_no"):
        simulate(settings=config(chrom_cna_no=4))
    with pytest.raises(ValueError, match="shape"):
        simulate(state=np.ones(8, dtype=np.int32))
    with pytest.raises(ValueError, match="dtype"):
        simulate(state=before.astype(np.int64))
    with pytest.raises(ValueError, match="boolean array"):
        simulate(ref=hetero.astype(np.int32))
    with pytest.raises(ValueError, match="label span"):
        simulate(status=[None, None, None, ("cna", 2, 1), ("cna", 2, 1), None, None, None])
    with pytest.raises(ValueError, match="label span"):
        simulate(status=[("cna", 1, 1), None, ("cna", 1, 1), None, None, None, None, None])
    with pytest.raises(ValueError, match="Whole-chromosome"):
        simulate(status=[("whole-chrom-cna", 1, 1)] + [None] * 7)
    with pytest.raises(ValueError, match="Invalid coordinates"):
        simulate(coordinates=replace(layout, bins=(replace(layout.bins[0], start=2), *layout.bins[1:])))
    corrupted_config = config()
    corrupted_config.weights[0] = 0.5
    with pytest.raises(ValidationError, match="sum to 1"):
        simulate(settings=corrupted_config)
    assert np.all(before == 1) and not hetero.any()


def test_rejects_nondiploid_or_heterogeneous_wgd_span_before_writing():
    layout = genome(("tiny", 11, 6))
    before = np.array([[2, 2], [3, 3]], dtype=np.int32)
    rng = Draws(("coin", 1), *span(2))
    with pytest.raises(ValueError, match="uniform symmetric WGD"):
        simulate_post_wgd_clone_cnas(
            layout, before, ["wgd"] * 2, config(), CNAStateConfig(), rng,
            identities=("root", "clone"), probability=1,
        )
    rng.done()
    with pytest.raises(ValueError, match="diploid baseline"):
        simulate_ordinary_clone_cnas(
            layout, before, reference(layout), config(), CNAStateConfig(), Draws(("coin", 1), *span(2)),
            identities=("root", "clone"), parent_status=[None, None],
        )
    assert before.tolist() == [[2, 2], [3, 3]]


def test_zero_requests_and_probability_and_fully_occupied_cases(layout):
    before = initialize_normal_cn(layout.n_bins)
    all_none = empty_cna_status(layout.n_bins)
    rng = Draws(*([("coin", 0)] * layout.n_bins))
    cn, tags, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout), config(cna_prob=0), CNAStateConfig(), rng, identities=("r", "c"),
    )
    rng.done()
    assert not rows and tags == all_none and np.array_equal(cn, before)
    all_none[0] = ("cna", 1, 1)
    assert tags[0] is None and next_event_id(tags) == 1
    occupied = [("cna", 1, i + 1) for i in range(layout.n_bins)]
    rng = Draws(("shuffle", None))
    _, inherited, rows = simulate_ordinary_clone_cnas(
        layout, before, reference(layout), config(loh_cna_no=3), CNAStateConfig(), rng,
        identities=("p", "c"), parent_status=occupied,
    )
    rng.done()
    assert inherited == occupied and not rows
    _, temporary, rows = simulate_cell_cnas(
        layout, before, occupied, reference(layout), config(), CNAStateConfig(), Draws(),
        identities=("p", "c"), probability=1,
    )
    assert temporary == tags and not rows


def test_random_replay_uses_only_the_supplied_generator(layout):
    before = initialize_normal_cn(layout.n_bins)
    random_state = random.getstate()
    np_state = np.random.get_state()

    def run():
        return simulate_ordinary_clone_cnas(
            layout, before, reference(layout, 0, 4, 5), config(chrom_cna_no=1, loh_cna_no=3, cna_prob=1),
            CNAStateConfig(), np.random.default_rng(42), identities=("root", "clone"),
        )

    cn, tags, rows = run()
    cn2, tags2, rows2 = run()
    assert np.array_equal(cn, cn2) and tags == tags2 and rows == rows2
    assert random.getstate() == random_state
    after = np.random.get_state()
    assert np_state[0] == after[0] and np.array_equal(np_state[1], after[1]) and np_state[2:] == after[2:]
