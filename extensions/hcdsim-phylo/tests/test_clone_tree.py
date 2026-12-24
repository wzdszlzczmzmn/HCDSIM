import numpy as np
import pytest

from hcdsim_phylo.config import CloneTreeConfig
from hcdsim_phylo.tree import clone_tree
from hcdsim_phylo.tree.clone_tree import (
    TreeNode,
    assign_cells_to_all_nodes,
    balance_tree,
    build_tree_beta_splitting,
    determine_num_children,
    evaluate_tree_balance,
    generate_tree_beta,
    iter_nodes,
    validate_tree,
)


def _add_child(parent, number):
    child = TreeNode(f"clone{number}", parent=parent, depth=parent.depth + 1, id=number)
    parent.children.append(child)
    return child


def _chain(depth):
    root = TreeNode("normal")
    parent = root
    for number in range(1, depth + 1):
        parent = _add_child(parent, number)
    return root


def _deep_siblings():
    root = _chain(2)
    parent = list(iter_nodes(root))[-1]
    _add_child(parent, 3)
    _add_child(root, 4)
    _add_child(parent, 5)
    return root


def test_node_identity_and_independent_children():
    root = TreeNode("normal")
    other = TreeNode("normal")
    child = _add_child(root, 1)

    assert root != other
    assert other.children == []
    assert validate_tree(root) == [root, child]


def test_clone_node_keeps_original_positional_constructor():
    root = TreeNode("normal")
    node = TreeNode("clone1", root, [], 1, 12, 4, (0.2, 0.8), 0.5)
    root.children.append(node)
    assert validate_tree(root) == [root, node]
    assert (node.cell_no, node.id, node.interval, node.edge_length) == (12, 4, (0.2, 0.8), 0.5)
    assert node.node_type == "clone_founder" and node.clone_id is None


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("cycle", "Cycle or repeated"),
        ("reused", "Cycle or repeated"),
        ("depth", "Invalid parent or depth"),
        ("parent", "Invalid parent or depth"),
        ("name", "duplicate node name"),
        ("id", "Duplicate node ID"),
    ],
)
def test_tree_validation(corruption, message):
    root = _chain(2)
    first, second = list(iter_nodes(root))[1:]
    if corruption == "cycle":
        second.children.append(root)
    elif corruption == "reused":
        first.children.append(second)
    elif corruption == "depth":
        second.depth = 1
    elif corruption == "parent":
        second.parent = root
    elif corruption == "name":
        second.name = first.name
    else:
        second.id = first.id

    with pytest.raises(ValueError, match=message):
        validate_tree(root)


def test_scripted_topology_and_beta_splits_use_no_branch_length_draws():
    class ScriptedRng:
        def __init__(self):
            self.calls = []
            self.draws = iter([np.array([0.75, 0.25]), 0.95, 0.4])
            self.geometric_draws = iter([2, 1])

        def geometric(self, probability):
            self.calls.append(("geometric", probability))
            return next(self.geometric_draws)

        def beta(self, alpha, beta, size=None):
            self.calls.append(("beta", alpha, beta, size))
            return next(self.draws)

    rng = ScriptedRng()
    root = build_tree_beta_splitting(4, 2.0, 5.0, 4, rng)
    assert rng.calls == [
        ("geometric", 0.5),
        ("beta", 2.0, 5.0, 2),
        ("beta", 2.0, 5.0, None),
        ("geometric", 0.5),
        ("beta", 2.0, 5.0, None),
    ]
    nodes = validate_tree(root)
    assert [node.id for node in nodes] == [0, 1, 2, 3, 4]
    assert [node.name for node in nodes] == ["normal", "clone1", "clone2", "clone3", "clone4"]
    assert [node.depth for node in nodes] == [0, 1, 1, 1, 2]
    assert nodes[4].parent is nodes[3]
    assert [node.interval for node in nodes[1:]] == [
        (0, 0.25), (0.25, 0.75), (0.75, 1), (0.75, 0.85)
    ]
    assert all(node.edge_length is None for node in nodes)


def test_geometric_count_and_binary_shortcut():
    class ScriptedRng:
        def __init__(self):
            self.calls = []

        def geometric(self, probability):
            self.calls.append(probability)
            return 8

    rng = ScriptedRng()
    assert determine_num_children(2, rng) == 2
    assert rng.calls == []
    assert determine_num_children(4, rng) == 4
    assert rng.calls == [0.5]


@pytest.mark.parametrize("max_children", [2, 4, 6])
def test_unbalanced_tree_has_exact_count_and_obeys_degree(max_children):
    root = build_tree_beta_splitting(63, 10, 10, max_children, np.random.default_rng(10))
    nodes = validate_tree(root)
    assert len(nodes) == 64
    assert max(len(node.children) for node in nodes) <= max_children
    assert all(node.edge_length is None for node in nodes)


def test_balance_uses_original_threshold_and_batch_pruning():
    root = _chain(2)
    deep_parent = list(iter_nodes(root))[-1]
    first = _add_child(deep_parent, 3)
    _add_child(root, 4)
    second = _add_child(deep_parent, 5)
    deep_parent.edge_length = 0.23
    deep_parent.interval = (0.2, 0.7)

    # For depths [0, 1, 1, 2, 3, 3], the threshold crosses 3 between 0.8 and 1.
    balance_tree(root, 0)
    balance_tree(root, 0.8)
    assert deep_parent.children == [first, second]
    balance_tree(root, 1)
    assert [node.id for node in validate_tree(root)] == [0, 1, 4, 2]
    assert first.parent is second.parent is None
    assert deep_parent.edge_length == 0.23
    assert deep_parent.interval == (0.2, 0.7)

    unary = _chain(3)
    balance_tree(unary, 1)
    assert len(validate_tree(unary)) == 4


def test_balance_evaluation_counts_batch_without_mutating_tree_or_rng():
    root = _deep_siblings()
    nodes = validate_tree(root)
    for node in nodes:
        node.cell_no = node.id * 2
        node.interval = (0.1 * node.id, 1.0)
        node.edge_length = 0.01 * node.id
    children = [tuple(node.children) for node in nodes]
    rng = np.random.default_rng(42)
    rng_state = rng.bit_generator.state
    numpy_state = np.random.get_state()
    fields = [vars(node).copy() for node in nodes]
    equality_factor = np.sqrt(11) / 4 - 0.01
    depths = [0, 1, 1, 2, 3, 3]
    assert np.mean(depths) + np.std(depths) * (1 / (equality_factor + 0.01)) == 3

    assert evaluate_tree_balance(root, 0) == 0
    assert evaluate_tree_balance(root, 0.8) == 0
    assert evaluate_tree_balance(root, equality_factor) == 0
    assert evaluate_tree_balance(root, 1) == 2
    assert [vars(node) for node in nodes] == fields
    assert [tuple(node.children) for node in nodes] == children
    assert rng.bit_generator.state == rng_state
    final_numpy = np.random.get_state()
    np.testing.assert_array_equal(numpy_state[1], final_numpy[1])
    assert (numpy_state[0], *numpy_state[2:]) == (final_numpy[0], *final_numpy[2:])

    pruned = _deep_siblings()
    balance_tree(pruned, 1)
    assert len(nodes) - len(validate_tree(pruned)) == evaluate_tree_balance(root, 1)


def test_balance_evaluation_skips_disabled_and_small_trees(monkeypatch):
    def unexpected_threshold(*args, **kwargs):
        pytest.fail("This evaluation should not calculate a threshold")

    monkeypatch.setattr(clone_tree.np, "mean", unexpected_threshold)
    assert evaluate_tree_balance(_deep_siblings(), 0) == 0
    assert evaluate_tree_balance(_chain(0), 1) == 0
    assert evaluate_tree_balance(_chain(1), 1) == 0


def test_balance_evaluation_excludes_internal_nodes_and_only_children():
    root = _deep_siblings()
    deep_parent = list(iter_nodes(root))[3]
    _add_child(deep_parent.children[0], 6)
    _add_child(root, 7)
    _add_child(root, 8)
    # Of the three nodes above the threshold, only clone5 is a leaf with a sibling.
    assert evaluate_tree_balance(root, 1) == 1


def test_candidate_ties_keep_first_and_depth_is_not_a_hard_limit(monkeypatch):
    first = _chain(6)
    second = _chain(4)
    _add_child(second, 5)
    _add_child(second, 6)
    candidates = iter([first, *[second] * 19])
    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", lambda *args: next(candidates))
    config = CloneTreeConfig(
        clone_no=7, cell_no=7, max_tree_depth=5, tree_depth_sigma=0, tree_balance_factor=0,
    )

    assert generate_tree_beta(config, np.random.default_rng(1)) is first
    with pytest.raises(StopIteration):
        next(candidates)


def test_candidate_stops_at_inclusive_depth_tolerance_when_balance_disabled(monkeypatch):
    accepted = _chain(4)
    calls = []

    def build_candidate(*args):
        calls.append(args[0])
        return accepted

    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", build_candidate)
    config = CloneTreeConfig(
        clone_no=5, cell_no=5, max_tree_depth=3, tree_depth_sigma=1, tree_balance_factor=0,
    )

    assert generate_tree_beta(config, np.random.default_rng(1)) is accepted
    assert calls == [4]


def test_candidate_prefers_smaller_depth_difference_at_equal_pruning_count(monkeypatch):
    first = _chain(6)
    second = _chain(4)
    _add_child(second, 5)
    _add_child(second, 6)
    candidates = iter([first, second])
    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", lambda *args: next(candidates))
    config = CloneTreeConfig(
        clone_no=7, cell_no=7, max_tree_depth=4, tree_depth_sigma=0, tree_balance_factor=0,
    )

    assert generate_tree_beta(config, np.random.default_rng(1)) is second


def test_candidate_prefers_fewer_pruning_candidates_and_returns_best_after_20(monkeypatch):
    depth_match = _deep_siblings()
    balance_match = _chain(5)
    candidates = iter([depth_match, balance_match, *[depth_match] * 18])

    def unexpected_pruning(*args):
        pytest.fail("Random tree generation must preserve every node")

    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", lambda *args: next(candidates))
    monkeypatch.setattr(clone_tree, "balance_tree", unexpected_pruning)
    config = CloneTreeConfig(clone_no=6, cell_no=6, max_tree_depth=3, tree_balance_factor=1)
    root, selection = clone_tree._generate_tree_beta(config, np.random.default_rng(1))
    assert root is balance_match
    assert selection.candidate_attempts == 20
    assert selection.selected_candidate_index == 2
    assert selection.pruning_candidate_count == 0
    assert selection.tree_depth_diff == 2
    with pytest.raises(StopIteration):
        next(candidates)


def test_candidate_stops_when_both_criteria_are_met(monkeypatch):
    exact_depth = _deep_siblings()
    only_balance = _chain(5)
    both = _chain(3)
    _add_child(both, 4)
    _add_child(both, 5)
    candidates = iter([exact_depth, only_balance, both])
    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", lambda *args: next(candidates))
    config = CloneTreeConfig(clone_no=6, cell_no=6, max_tree_depth=3, tree_balance_factor=1)

    assert generate_tree_beta(config, np.random.default_rng(1)) is both


@pytest.mark.parametrize("factor", [0, 0.5, 0.8, 1])
@pytest.mark.parametrize("clone_no", [2, 5, 10, 20, 50, 100])
def test_selected_tree_has_exact_count(clone_no, factor):
    config = CloneTreeConfig(
        clone_no=clone_no, cell_no=clone_no, tree_balance_factor=factor,
    )
    root = generate_tree_beta(config, np.random.default_rng(0))
    assert len(validate_tree(root)) == clone_no


def test_unreachable_depth_still_returns_complete_tree():
    config = CloneTreeConfig(clone_no=100, cell_no=100, max_tree_depth=2, max_node_children=4)
    root, selection = clone_tree._generate_tree_beta(config, np.random.default_rng(0))
    nodes = validate_tree(root)
    assert len(nodes) == 100
    assert selection.tree_depth_diff == max(node.depth for node in nodes) - 2 > 0
    assert selection.candidate_attempts == 20


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("too few", "has 3 nodes, expected 5 including normal"),
        ("too many", "has 6 nodes, expected 5 including normal"),
        ("cycle", "Cycle or repeated"),
        ("degree", "exceeds max_node_children"),
        ("root", "root named 'normal'"),
        ("type", "object that is not a TreeNode"),
    ],
)
def test_invalid_candidate_fails_on_first_attempt(monkeypatch, defect, message):
    root = _chain({"too few": 2, "too many": 5, "degree": 0}.get(defect, 4))
    if defect == "cycle":
        list(iter_nodes(root))[-1].children.append(root)
    elif defect == "degree":
        for number in range(1, 5):
            _add_child(root, number)
    elif defect == "root":
        root.name = "wrong"
    elif defect == "type":
        root.children.append(object())
    calls = []

    def build(*args):
        calls.append(root)
        return root

    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", build)
    config = CloneTreeConfig(clone_no=5, cell_no=5, max_node_children=3)
    with pytest.raises(ValueError, match=f"candidate 1.*{message}"):
        generate_tree_beta(config, np.random.default_rng(1))
    assert calls == [root]


def test_candidate_program_error_is_not_treated_as_a_rejection(monkeypatch):
    def broken(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr(clone_tree, "build_tree_beta_splitting", broken)

    with pytest.raises(RuntimeError, match="test failure"):
        generate_tree_beta(CloneTreeConfig(), np.random.default_rng(1))


@pytest.mark.parametrize(
    ("cell_no", "proportions", "expected"),
    [
        (103, [0.1, 0.4, 0.3, 0.2], [10, 41, 31, 21]),
        (1000, [0.1, 0.4, 0.3, 0.2], [100, 400, 300, 200]),
        (1000, None, [167, 167, 167, 167, 166, 166]),
        (3, [0.5, 0.5], [2, 1]),
        (3, [0.8, 0.2], [2, 1]),
        (4, None, [1, 1, 1, 1]),
        # Float multiplication would rank clone1 above normal despite the exact tie.
        (5, [0.29, 0.49, 0.22], [2, 2, 1]),
        (50, [0.58, 0.42], [29, 21]),
        (10**18 + 3, None, [500000000000000002, 500000000000000001]),
    ],
)
def test_largest_remainder_changes_only_cell_counts(cell_no, proportions, expected, monkeypatch):
    def unexpected_rng(*args, **kwargs):
        pytest.fail("Deterministic allocation must not create a random generator")

    monkeypatch.setattr(clone_tree.np.random, "default_rng", unexpected_rng)
    root = _chain(len(expected) - 1)
    nodes = validate_tree(root)
    for node in nodes:
        node.interval = (0.2, 0.8)
        node.edge_length = node.id / 10
    before = [{**vars(node), "children": node.children.copy()} for node in nodes]
    names = [node.name for node in nodes]
    mapping = None if proportions is None else dict(reversed(list(zip(names, proportions, strict=True))))
    config = CloneTreeConfig(clone_no=len(nodes), cell_no=cell_no, clone_proportions=mapping)
    assert assign_cells_to_all_nodes(root, config) is None
    assert [node.cell_no for node in nodes] == expected
    assert all(type(node.cell_no) is int and node.cell_no > 0 for node in nodes)
    assert sum(node.cell_no for node in nodes) == cell_no
    assert [vars(node) for node in nodes] == [
        dict(fields, cell_no=count) for fields, count in zip(before, expected, strict=True)
    ]


def test_allocation_uses_id_instead_of_traversal_order_for_ties():
    root = TreeNode("normal")
    second = _add_child(root, 2)
    first = _add_child(root, 1)
    assign_cells_to_all_nodes(root, CloneTreeConfig(clone_no=3, cell_no=5))
    assert (root.cell_no, first.cell_no, second.cell_no) == (2, 2, 1)


def test_zero_cell_error_leaves_counts_unchanged():
    root = _chain(1)
    root.cell_no, root.children[0].cell_no = 3, 7
    config = CloneTreeConfig(cell_no=10, clone_proportions={"normal": 0.99, "clone1": 0.01})
    with pytest.raises(ValueError, match="Zero observed cells.*clone1.*increase cell_no"):
        assign_cells_to_all_nodes(root, config)
    assert [node.cell_no for node in iter_nodes(root)] == [3, 7]


def test_direct_allocation_checks_actual_names_and_node_count():
    root = _chain(1)
    config = CloneTreeConfig(clone_proportions={"normal": 0.5, "clone1": 0.5})
    root.children[0].name = "other"
    with pytest.raises(ValueError, match="Missing:.*other.*Extra:.*clone1"):
        assign_cells_to_all_nodes(root, config)
    _add_child(root, 2)
    with pytest.raises(ValueError, match="has 3 nodes, expected 2"):
        assign_cells_to_all_nodes(root, config)
    assert all(node.cell_no == 0 for node in iter_nodes(root))
