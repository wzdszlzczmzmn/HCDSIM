import random

import numpy as np
import pytest
from cell_cna_replay import replay_full_tree
from pydantic import ValidationError
from test_cna_events import Draws, genome

from hcdsim_phylo import cell_evolution
from hcdsim_phylo.cell_evolution import (
    CellCNAState,
    _compatible_cell_config,
    merge_cell_status,
    simulate_cell_cna_states,
    simulate_inherited_cell_cnas,
)
from hcdsim_phylo.clone_evolution import simulate_clone_cna_states
from hcdsim_phylo.config import (
    CellCNAEventConfig,
    CellTreeConfig,
    CNAEventConfig,
    CNAStateConfig,
)
from hcdsim_phylo.events import is_wgd_lineage, simulate_cell_cnas
from hcdsim_phylo.genome.state import initialize_normal_cn
from hcdsim_phylo.tree.clone_tree import iter_nodes
from hcdsim_phylo.tree.integration import integrate_cell_trees
from hcdsim_phylo.tree.io import load_tree_from_newick


def _rng(key):
    return np.random.default_rng(np.random.SeedSequence(42, spawn_key=(key,)))


def _prepare(layout, source, quotas, limits, *, wgd=False, max_children=2):
    root = load_tree_from_newick(source)
    for node in iter_nodes(root):
        node.cell_no = quotas[node.name]
    full = integrate_cell_trees(root, CellTreeConfig(max_node_children=max_children),
                                np.random.SeedSequence(42, spawn_key=(2,)))
    hetero = np.arange(layout.n_bins) % 2 == 0
    cn = initialize_normal_cn(layout.n_bins)
    states = simulate_clone_cna_states(
        root, layout, cn, hetero, CNAEventConfig(cna_prob=0, chrom_cna_no=0, loh_cna_no=0,
                                              wgd=wgd, max_ploidy=4 if wgd else None),
        limits, _rng(4),
    )
    return full, states, hetero


@pytest.fixture
def tiny():
    return genome(("A", 35, 15), ("B", 8, 4))


def test_cell_config_defaults_do_not_share_lists():
    requested, independent = CellCNAEventConfig(), CellCNAEventConfig()
    clone = CNAEventConfig()
    compatible = _compatible_cell_config(requested)
    assert requested.model_dump() == {
        "cna_prob": .02, "del_prob": .2, "cna_copy_param": .5,
        "weights": [.3, .4, .2, .1], "lambdas": [5, 20, 100, 300],
    }
    assert compatible.model_dump() == clone.model_dump()
    assert requested.weights is not compatible.weights and requested.lambdas is not compatible.lambdas
    compatible.weights[0] = 0.9
    requested.lambdas[0] = 100
    assert clone.weights == independent.weights == requested.weights
    assert clone.lambdas == independent.lambdas == compatible.lambdas


@pytest.mark.parametrize("bad", [
    {"cna_prob": -1}, {"cna_prob": float("nan")}, {"del_prob": 1.1}, {"del_prob": True},
    {"cna_copy_param": 0}, {"cna_copy_param": float("inf")}, {"weights": [-1, 0, 0, 2]},
    {"weights": []}, {"weights": [0.2] * 4}, {"weights": [1]}, {"lambdas": [-1, 0, 0, 0]},
    {"lambdas": [2.0, 0, 0, 0]}, {"lambdas": [2**63, 0, 0, 0]},
    {"wgd": True}, {"chrom_cna_no": 1}, {"unique_ratio": 1}, {"max_cna_value": 4},
])
def test_cell_config_rejects_invalid_fields(bad):
    with pytest.raises(ValidationError):
        CellCNAEventConfig.model_validate(bad)


def test_merge_preserves_history_and_orders_new_ids_by_local_id(tiny):
    parent = [None, ("cna", 1, 7), None, None, None]
    temporary = [("cna", 1, 7), None, ("cna", 1, 2), ("cna", 1, 8), ("cna", 1, 3)]
    merged = merge_cell_status(tiny, parent, temporary)
    assert merged == [("cna", 1, 10), parent[1], ("cna", 1, 8), ("cna", 1, 11), ("cna", 1, 9)]
    assert parent == [None, ("cna", 1, 7), None, None, None]
    assert temporary[0] == ("cna", 1, 7)
    free = [None] * tiny.n_bins
    assert merge_cell_status(tiny, free, free) == free
    assert merge_cell_status(tiny, free, free) is not free


def test_merge_wgd_converts_only_new_reservations(tiny):
    parent = ["wgd", "wgd", ("post-wgd-dup", 1, 5), "wgd", "wgd"]
    temporary = [("cna", 2, 0), ("cna", 2, 0), None, ("cna", 1, 2), ("cna", 1, 1)]
    merged = merge_cell_status(tiny, parent, temporary)
    assert merged == [("post-wgd-dup", 2, 6)] * 2 + [
        ("post-wgd-dup", 1, 5), ("post-wgd-dup", 1, 8), ("post-wgd-dup", 1, 7),
    ]
    assert is_wgd_lineage(merged)
    assert merge_cell_status(tiny, merged, [None] * tiny.n_bins) == merged
    assert parent[0] == "wgd" and temporary[0] == ("cna", 2, 0)


@pytest.mark.parametrize("illegal", [
    "parent_length", "temp_length", "span", "broken", "duplicate", "chromosome", "negative",
    "bool_id", "kind", "ordinary_overlap", "wgd_overlap", "mixed_wgd",
])
def test_merge_rejects_illegal_states(tiny, illegal):
    parent, temporary = [None] * tiny.n_bins, [None] * tiny.n_bins
    if illegal == "parent_length":
        parent.pop()
    elif illegal == "temp_length":
        temporary.pop()
    elif illegal == "span":
        temporary[0] = ("cna", 0, 0)
    elif illegal == "broken":
        temporary[0] = ("cna", 2, 0)
    elif illegal == "duplicate":
        temporary[0] = temporary[2] = ("cna", 1, 0)
    elif illegal == "chromosome":
        temporary[3:] = [("cna", 2, 0)] * 2
    elif illegal == "negative":
        temporary[0] = ("cna", 1, -1)
    elif illegal == "bool_id":
        temporary[:2] = [("cna", 2, 1), ("cna", 2, True)]
    elif illegal == "kind":
        temporary[0] = ("cnn", 1, 0)
    elif illegal == "ordinary_overlap":
        parent[0] = temporary[0] = ("cna", 1, 0)
    elif illegal == "wgd_overlap":
        parent[:] = ["wgd"] * tiny.n_bins
        parent[0], temporary[0] = ("post-wgd-dup", 1, 5), ("cna", 1, 0)
    else:
        parent[0], parent[1] = "wgd", ("cna", 1, 0)
    with pytest.raises(ValueError):
        merge_cell_status(tiny, parent, temporary)


class FirstCandidate:
    """Give the first candidate exactly one threshold-controlled event per edge."""

    def __init__(self, expected_probability, copies):
        self.probability = expected_probability
        self.copies = copies
        self.shuffles = 0

    def shuffle(self, available):
        assert available == [0]
        self.shuffles += 1

    def binomial(self, n, probability):
        assert n == 1
        if probability == 0:
            return 0
        assert probability == self.probability
        return int(probability > self.probability / 2)

    def choice(self, _options, *, p=None):
        return 0 if p is not None else "both"

    def poisson(self, _mean):
        return 1

    def geometric(self, _p):
        return self.copies


@pytest.mark.parametrize("wgd,no_change", [(False, False), (False, True), (True, False), (True, True)])
def test_real_multigeneration_events_and_frozen_regions(wgd, no_change):
    layout = genome(("A", 7, 4))
    limits = CNAStateConfig(max_cna_value=4 if wgd and no_change else 10)
    full, clones, hetero = _prepare(layout, "(tumor)normal;", {"normal": 3, "tumor": 3}, limits, wgd=wgd)
    rng = FirstCandidate((0.02 if wgd else 0.1) * 0.6, 1 if no_change else 2)
    cells = simulate_cell_cna_states(full, clones, layout, hetero,
                                    CellCNAEventConfig(cna_prob=.6, del_prob=0), limits, rng)
    tumor = full.children[0]
    attachment = tumor.children[-1]
    ancestor = next(n for n in attachment.children if n.children)
    changed = cells[ancestor.id]
    assert rng.shuffles == 2  # The eligible siblings draw once; both descendants of the ancestor are frozen.
    assert cells[attachment.id].changes == [] and cells[attachment.id].cna_status == clones[tumor.id].cna_status
    assert changed.cna_status == [("post-wgd-dup" if wgd else "cna", 1, 1)]
    assert bool(changed.changes) is not no_change
    for child in ancestor.children:
        leaf = cells[child.id]
        np.testing.assert_array_equal(leaf.cn, changed.cn)
        assert not np.shares_memory(leaf.cn, changed.cn)
        assert leaf.cna_status == changed.cna_status and leaf.cna_status is not changed.cna_status
        assert not leaf.changes
    for node in iter_nodes(full):
        if node.id in cells and node.clone_id == full.id:
            state = cells[node.id]
            assert state.cn[0].tolist() == [1, 1] and state.cna_status is None and not state.changes
    assert replay_full_tree(full, layout, clones, cells, limits.max_cna_value)["local_nodes"] == len(cells)


@pytest.mark.parametrize("wgd", [False, True])
def test_zero_probability_preserves_original_draw_path(tiny, wgd):
    config = CNAEventConfig(cna_prob=0)
    parent = CellCNAState(
        np.full((tiny.n_bins, 2), 2 if wgd else 1, dtype=np.int32),
        ["wgd" if wgd else None] * tiny.n_bins, [],
    )
    rng = Draws(("shuffle", None), *[("coin", 0)] * tiny.n_bins)
    result = simulate_inherited_cell_cnas(
        parent, tiny, np.zeros(tiny.n_bins, dtype=np.bool_), config, CNAStateConfig(), rng, identities=("p", "c"),
    )
    rng.done()
    assert rng.calls[1:] == [("coin", 0)] * tiny.n_bins
    assert result.cna_status == parent.cna_status and result.cna_status is not parent.cna_status
    assert not result.changes and not np.shares_memory(result.cn, parent.cn)


@pytest.mark.parametrize("wgd", [False, True])
def test_single_cell_clones_and_normal_draw_nothing(tiny, wgd):
    full, clones, hetero = _prepare(tiny, "(tumor)normal;", {"normal": 7, "tumor": 1},
                                     CNAStateConfig(), wgd=wgd)
    rng = Draws()
    cells = simulate_cell_cna_states(full, clones, tiny, hetero, CellCNAEventConfig(), CNAStateConfig(), rng)
    rng.done()
    tumor = full.children[0]
    leaf = tumor.children[-1]
    assert leaf.node_type == "observed_cell"
    state, founder = cells[leaf.id], clones[tumor.id]
    np.testing.assert_array_equal(state.cn, founder.cn)
    assert state.cna_status == founder.cna_status and state.cna_status is not founder.cna_status
    assert not state.changes and all(not c.changes for c in cells.values())
    assert sum(node.node_type == "cell_ancestor" and node.clone_id == full.id for node in iter_nodes(full)) > 1


def test_full_bfs_calls_eligible_edges_once_with_actual_parent(tiny, monkeypatch):
    limits = CNAStateConfig()
    full, clones, hetero = _prepare(
        tiny, "((b)c,d,a)normal;", {"normal": 5, "b": 5, "c": 7, "d": 1, "a": 6},
        limits, wgd=True, max_children=3,
    )
    rng = Draws()
    calls = []

    def edge(parent, layout, reference, config, state_config, generator, *, identities):
        assert generator is rng
        calls.append((identities, is_wgd_lineage(parent.cna_status), config))
        return CellCNAState(parent.cn.copy(), parent.cna_status.copy(), [])

    monkeypatch.setattr(cell_evolution, "simulate_inherited_cell_cnas", edge)
    cells = simulate_cell_cna_states(full, clones, tiny, hetero, CellCNAEventConfig(), limits, rng)
    nodes = list(iter_nodes(full))
    expected = [
        (node.parent.name, node.name) for node in nodes if node.node_type != "clone_founder"
        and node.clone_id != full.id and node.parent.node_type == "cell_ancestor"
    ]
    assert [row[0] for row in calls] == expected
    assert {row[1] for row in calls} == {True, False}
    assert len({id(row[2]) for row in calls}) == 1
    assert list(cells) == [node.id for node in nodes if node.node_type != "clone_founder"]


@pytest.mark.parametrize("scenario", ["ordinary", "mixed", "mixed_single", "zero"])
def test_full_tree_replay_and_rng_isolation(scenario):
    layout = genome(("z", 1041, 505), ("a", 751, 429))
    limits = CNAStateConfig()
    quotas = {"normal": 5, "x": 7, "x1": 1, "a": 8, "b": 3}
    if scenario == "mixed_single":
        quotas["x"] = 1
    full, clones, hetero = _prepare(layout, "((x1)x,a,b)normal;", quotas, limits,
                                     wgd=scenario.startswith("mixed"), max_children=3)
    config = CellCNAEventConfig(cna_prob=0 if scenario == "zero" else .8, weights=[1], lambdas=[2])
    snapshot = [(n, n.id, n.name, n.clone_id, n.parent, tuple(n.children)) for n in iter_nodes(full)]
    before = {key: (s.cn.copy(), None if s.cna_status is None else s.cna_status.copy(), list(s.changes))
              for key, s in clones.items()}
    first_rng, second_rng = _rng(5), _rng(5)
    global_python, global_numpy = random.getstate(), np.random.get_state()
    first = simulate_cell_cna_states(full, clones, layout, hetero, config, limits, first_rng)
    second = simulate_cell_cna_states(full, clones, layout, hetero, config, limits, second_rng)
    quiet = simulate_cell_cna_states(full, clones, layout, hetero, CellCNAEventConfig(cna_prob=0), limits, _rng(5))
    assert list(first) == list(second) and first_rng.bit_generator.state == second_rng.bit_generator.state
    assert random.getstate() == global_python
    np.testing.assert_equal(np.random.get_state(), global_numpy)
    assert [(n, n.id, n.name, n.clone_id, n.parent, tuple(n.children)) for n in iter_nodes(full)] == snapshot
    combined = [*clones.values(), *first.values()]
    assert len({state.cn.ctypes.data for state in combined}) == len(combined)
    assert len({id(state.changes) for state in combined}) == len(combined)
    labels = [state.cna_status for state in combined if state.cna_status is not None]
    assert len({id(table) for table in labels}) == len(labels)
    for key, state in clones.items():
        expected, tags, changes = before[key]
        np.testing.assert_array_equal(state.cn, expected)
        assert state.cna_status == tags and state.changes == changes
    for key in first:
        left, right = first[key], second[key]
        np.testing.assert_array_equal(left.cn, right.cn)
        assert not np.shares_memory(left.cn, right.cn)
        assert left.cna_status == right.cna_status and left.changes == right.changes
        assert left.changes is not right.changes
        if left.cna_status is not None:
            assert left.cna_status is not right.cna_status
    assert not any(state.changes for state in quiet.values())
    assert bool(sum(len(state.changes) for state in first.values())) == (scenario != "zero")
    assert replay_full_tree(full, layout, clones, first, limits.max_cna_value)["local_nodes"] == len(first)
    assert replay_full_tree(full, layout, clones, quiet, limits.max_cna_value)["local_nodes"] == len(quiet)


@pytest.mark.parametrize("invalid", [
    "missing", "extra", "bool_key", "id", "duplicate", "role", "ownership", "founder_parent", "attachment", "quota",
    "branch_length", "root_tags", "root_cn", "founder_cn", "founder_tags", "record", "hetero", "config", "mutated_list",
])
def test_invalid_inputs_are_rejected_before_any_rng(tiny, invalid):
    limits = CNAStateConfig()
    full, clones, hetero = _prepare(tiny, "(tumor)normal;", {"normal": 3, "tumor": 3}, limits)
    tumor = full.children[0]
    local = tumor.children[-1]
    config = CellCNAEventConfig()
    if invalid == "missing":
        del clones[tumor.id]
    elif invalid == "extra":
        clones[local.id] = clones[tumor.id]
    elif invalid == "bool_key":
        clones[True] = clones.pop(tumor.id)
    elif invalid == "id":
        local.id = -1
    elif invalid == "duplicate":
        local.id = tumor.id
    elif invalid == "role":
        local.node_type = "observed_cell"
    elif invalid == "ownership":
        local.clone_id = full.id
    elif invalid == "founder_parent":
        tumor.node_type = "cell_ancestor"
    elif invalid == "attachment":
        full.children.reverse()
    elif invalid == "quota":
        tumor.cell_no += 1
    elif invalid == "branch_length":
        local.edge_length = 0.0
    elif invalid == "root_tags":
        clones[full.id].cna_status = [None] * tiny.n_bins
    elif invalid == "root_cn":
        clones[full.id].cn[0, 0] = 0
    elif invalid == "founder_cn":
        clones[tumor.id].cn[0, 0] = 0
    elif invalid == "founder_tags":
        clones[tumor.id].cna_status = ["wgd"] + [None] * (tiny.n_bins - 1)
    elif invalid == "record":
        clones[tumor.id].changes = [["other", "tumor", "paternal", "DUP", "A:1-10", "10", "1->2"]]
    elif invalid == "hetero":
        hetero = hetero.astype(np.int32)
    elif invalid == "config":
        config = config.model_copy(update={"cna_prob": -1})
    else:
        config.weights[0] = 5
    rng = _rng(5)
    before = rng.bit_generator.state
    with pytest.raises(ValueError):
        simulate_cell_cna_states(full, clones, tiny, hetero, config, limits, rng)
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("wgd", [False, True])
def test_adapter_keeps_single_edge_cn_rows_and_final_rng(tiny, wgd):
    rng, direct_rng = _rng(5), _rng(5)
    config, limits = CNAEventConfig(cna_prob=1, weights=[1], lambdas=[0]), CNAStateConfig()
    parent = CellCNAState(
        np.full((tiny.n_bins, 2), 2 if wgd else 1, dtype=np.int32),
        ["wgd" if wgd else None] * tiny.n_bins, [],
    )
    parent.cna_status[0] = ("post-wgd-dup" if wgd else "cna", 1, 5)
    hetero = np.ones(tiny.n_bins, dtype=np.bool_)
    names = ("parent", "child")
    baseline, temporary, changes = simulate_cell_cnas(
        tiny, parent.cn, parent.cna_status, hetero, config, limits, direct_rng,
        identities=names, probability=0.02 if wgd else 0.1,
    )
    actual = simulate_inherited_cell_cnas(parent, tiny, hetero, config, limits, rng, identities=names)
    np.testing.assert_array_equal(actual.cn, baseline)
    assert actual.changes == changes
    assert actual.cna_status == merge_cell_status(tiny, parent.cna_status, temporary)
    assert rng.bit_generator.state == direct_rng.bit_generator.state
