import random

import numpy as np
import pytest
from pydantic import ValidationError

from hcdsim_phylo.config import CellTreeConfig, CloneTreeConfig
from hcdsim_phylo.tree import TreeNode, generate_cell_tree
from hcdsim_phylo.tree.cell_tree import _validate_cell_tree
from hcdsim_phylo.tree.clone_tree import validate_tree


class ScriptedRng:
    def __init__(self, beta=(), geometric=()):
        self.beta_draws = iter(beta)
        self.geometric_draws = iter(geometric)
        self.calls = []

    def beta(self, alpha, beta, size=None):
        self.calls.append(("beta", alpha, beta, size))
        return next(self.beta_draws)

    def geometric(self, probability):
        self.calls.append(("geometric", probability))
        return next(self.geometric_draws)


@pytest.mark.parametrize("value", [False, True, "1", 1.0, np.int64(1), None])
def test_num_cells_must_be_a_python_int(value):
    with pytest.raises(TypeError, match="num_cells.*int"):
        generate_cell_tree(value, CellTreeConfig(), ScriptedRng())


@pytest.mark.parametrize("value", [0, -1])
def test_num_cells_must_be_positive(value):
    with pytest.raises(ValueError, match="num_cells.*at least 1"):
        generate_cell_tree(value, CellTreeConfig(), ScriptedRng())


def test_invalid_configuration_fails_before_sampling():
    rng = ScriptedRng()
    with pytest.raises(TypeError, match="CellTreeConfig"):
        generate_cell_tree(2, CloneTreeConfig(), rng)
    with pytest.raises(ValidationError, match="max_node_children"):
        generate_cell_tree(2, CellTreeConfig().model_copy(update={"max_node_children": 1}), rng)
    assert rng.calls == []


def test_single_observed_cell_leaves_rng_untouched():
    rng = np.random.default_rng(4)
    before = rng.bit_generator.state
    root = generate_cell_tree(1, CellTreeConfig(), rng)
    assert rng.bit_generator.state == before
    assert validate_tree(root) == [root]
    assert root.name == "cell_node0" and root.id == root.depth == root.cell_no == 0
    assert root.node_type == "observed_cell"
    assert root.parent is root.edge_length is root.clone_id is None
    assert root.interval == (0.0, 1.0)


def test_two_leaf_tree_caps_degree_before_splitting():
    rng = ScriptedRng(beta=[0.25], geometric=[20])
    root = generate_cell_tree(2, CellTreeConfig(max_node_children=10), rng)
    assert [node.interval for node in root.children] == [(0.0, 0.25), (0.25, 1.0)]
    assert root.node_type == "cell_ancestor"
    assert all(child.node_type == "observed_cell" and child.parent is root for child in root.children)
    assert rng.calls == [("geometric", 0.5), ("beta", 10.0, 10.0, None)]


def test_final_split_uses_actual_degree_and_partitions_parent():
    rng = ScriptedRng(beta=[np.array([0.75, 0.25, 0.5]), 1.0, 0.25], geometric=[3, 3])
    root = generate_cell_tree(5, CellTreeConfig(tree_alpha=2, tree_beta=3), rng)
    assert rng.calls == [
        ("geometric", 0.5), ("beta", 2.0, 3.0, 3),
        ("beta", 2.0, 3.0, None), ("geometric", 0.5), ("beta", 2.0, 3.0, None),
    ]
    assert [n.interval for n in root.children] == [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1)]
    last = root.children[-1]
    assert last.node_type == "cell_ancestor"
    assert [(n.id, n.interval, n.depth) for n in last.children] == [
        (5, (0.75, 0.8125), 2), (6, (0.8125, 1), 2),
    ]
    assert sum(not n.children for n in validate_tree(root)) == 5


def test_leaf_selection_uses_ordered_list_and_appends_children():
    rng = ScriptedRng(beta=[0.1, 0.01, 0.5, 0.01, 0.5])
    root = generate_cell_tree(4, CellTreeConfig(max_node_children=2), rng)
    # After splitting node 1 the leaf order is [2, 3, 4], even though node 2's
    # interval starts after the intervals of nodes 3 and 4.
    assert [[c.id for c in node.children] for node in root.children] == [[3, 4], [5, 6]]
    assert rng.calls == [("beta", 10.0, 10.0, None)] * 5


def test_repeated_and_endpoint_beta_draws_allow_zero_width_intervals():
    root = generate_cell_tree(
        4, CellTreeConfig(), ScriptedRng(beta=[np.array([1.0, 0.0, 0.0])], geometric=[3]),
    )
    assert [child.interval for child in root.children] == [(0, 0), (0, 0), (0, 1), (1, 1)]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.01])
@pytest.mark.parametrize("at", ["selection", "single split", "multiple splits"])
def test_invalid_beta_samples_fail(at, bad):
    if at == "selection":
        draws, geometric, count, message = [0.5, bad], [1], 3, "leaf selection"
    elif at == "single split":
        draws, geometric, count, message = [bad], [1], 2, "split draws"
    else:
        draws, geometric, count, message = [np.array([0.2, bad])], [2], 3, "split draws"
    with pytest.raises(ValueError, match=message):
        generate_cell_tree(count, CellTreeConfig(), ScriptedRng(draws, geometric))


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("degree", "children, expected 2"),
        ("role", "must have node_type"),
        ("edge", "edge_length"),
        ("clone", "clone_id"),
        ("cell_no", "cell_no"),
        ("gap", "partition"),
        ("overlap", "partition"),
        ("inverted", "Invalid interval"),
        ("nonfinite", "Invalid interval"),
        ("root interval", "root interval"),
        ("parent", "Invalid parent"),
        ("leaf count", "observed leaves, expected"),
    ],
)
def test_local_validator_rejects_corrupted_trees(defect, message):
    root = generate_cell_tree(2, CellTreeConfig(), ScriptedRng(beta=[0.25], geometric=[1]))
    left, right = root.children
    if defect == "degree":
        root.children.pop()
    elif defect == "role":
        left.node_type = "clone_founder"
    elif defect == "edge":
        left.edge_length = 0.0
    elif defect == "clone":
        left.clone_id = 1
    elif defect == "cell_no":
        left.cell_no = 1
    elif defect == "gap":
        right.interval = (0.5, 1)
    elif defect == "overlap":
        right.interval = (0.1, 1)
    elif defect == "inverted":
        left.interval, right.interval = (0, -0.25), (-0.25, 1)
    elif defect == "nonfinite":
        left.interval, right.interval = (0, float("inf")), (float("inf"), 1)
    elif defect == "root interval":
        root.interval = (0, 0.5)
    elif defect == "parent":
        left.parent = None
    with pytest.raises(ValueError, match=message):
        _validate_cell_tree(root, 3 if defect == "leaf count" else 2, 4)


def _signature(nodes: list[TreeNode]) -> list[tuple]:
    return [
        (node.name, node.id, [child.id for child in node.children], node.depth, node.interval, node.node_type)
        for node in nodes
    ]


@pytest.mark.parametrize(("degree", "alpha", "beta"), [(2, 10, 10), (4, 0.1, 100), (8, 100, 0.1)])
def test_reproducible_local_trees_and_structural_invariants(degree, alpha, beta):
    config = CellTreeConfig(tree_alpha=alpha, tree_beta=beta, max_node_children=degree)
    before = config.model_dump()
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    first = validate_tree(generate_cell_tree(100, config, np.random.default_rng(42)))
    second = validate_tree(generate_cell_tree(100, config, np.random.default_rng(42)))
    assert _signature(first) == _signature(second)
    assert not set(first).intersection(second)
    assert all(a.children is not b.children for a, b in zip(first, second, strict=True))
    assert sorted(n.id for n in first) == list(range(len(first)))
    assert all(n.name == f"cell_node{n.id}" for n in first)
    leaves = [n for n in first if not n.children]
    assert len(leaves) == 100 and all(n.node_type == "observed_cell" for n in leaves)
    assert all(2 <= len(n.children) <= degree and n.node_type == "cell_ancestor" for n in first if n.children)
    assert all(n.cell_no == 0 and n.clone_id is None and n.edge_length is None for n in first)
    assert 100 + (98 + degree - 1) // (degree - 1) <= len(first) <= 199
    if degree == 2:
        assert len(first) == 199
    assert config.model_dump() == before
    assert random.getstate() == random_state
    after = np.random.get_state()
    np.testing.assert_array_equal(numpy_state[1], after[1])
    assert (numpy_state[0], *numpy_state[2:]) == (after[0], *after[2:])
