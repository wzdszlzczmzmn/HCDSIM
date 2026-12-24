import random
from collections import Counter

import numpy as np
import pytest
from numpy.random import SeedSequence, default_rng
from pydantic import ValidationError

from hcdsim_phylo.config import CellTreeConfig
from hcdsim_phylo.tree import TreeNode, integrate_cell_trees
from hcdsim_phylo.tree import integration as integration_module
from hcdsim_phylo.tree.clone_tree import iter_nodes, validate_tree


def _clone_tree() -> TreeNode:
    root = TreeNode("normal", id=10, cell_no=8, clone_id=111)
    first = TreeNode("clone A", parent=root, depth=1, id=22, cell_no=5, interval=(0.0, 0.3))
    second = TreeNode("clone B", parent=root, depth=1, id=2, cell_no=1, interval=(0.3, 0.7))
    root.children.extend((first, second))
    return root


def _fields(root):
    return [
        (node, id(node.children), dict(vars(node), children=tuple(node.children)))
        for node in validate_tree(root)
    ]


def _local_signature(node):
    nodes = sorted(iter_nodes(node), key=lambda item: item.id)
    rank = {item.id: i for i, item in enumerate(nodes)}
    return [
        (item.node_type, item.interval, item.depth - node.depth, [rank[child.id] for child in item.children])
        for item in nodes
    ]


@pytest.mark.parametrize("max_children", [2, 4])
def test_copy_conserves_skeleton_allocation_and_global_attributes(max_children):
    clone = _clone_tree()
    before = _fields(clone)
    config = CellTreeConfig(max_node_children=max_children)
    full = integrate_cell_trees(clone, config, SeedSequence(42))
    nodes = validate_tree(full)
    observed = [node for node in nodes if not node.children]

    assert _fields(clone) == before
    assert full is not clone and full.children is not clone.children
    assert [child.id for child in full.children[:-1]] == [22, 2]
    founders = {node.id: node for node in nodes if node.node_type == "clone_founder"}
    assert set(founders) == {2, 10, 22}
    for source in validate_tree(clone):
        copy = founders[source.id]
        assert copy is not source and copy.children is not source.children
        assert copy.name == source.name
        assert (copy.clone_id, copy.cell_no, copy.interval) == (source.id, source.cell_no, source.interval)
        assert copy.children[-1].clone_id == source.id
        assert copy.children[-1].interval == (0.0, 1.0)
        assert copy.children[-1].depth == source.depth + 1
    assert founders[2].children[-1].node_type == "observed_cell"
    assert founders[2].children[-1].name == "clone B_cell1"
    assert founders[2].children[-1].id == 23
    assert {node.id for node in nodes if node.id not in founders} == set(range(23, 23 + len(nodes) - 3))
    assert all(node.node_type == "observed_cell" for node in observed)
    assert Counter(node.clone_id for node in observed) == {2: 1, 10: 8, 22: 5}
    assert all(node.edge_length is None for node in nodes)
    assert all(node.cell_no == 0 for node in nodes if node.id not in founders)
    assert 3 + 14 <= len(nodes) <= 2 * 14
    if max_children == 2:
        assert len(nodes) == 28
    full.children[0].name = "mutable copy"
    assert _fields(clone) == before


def test_deep_single_child_skeleton_is_copied_iteratively():
    clone = founder = TreeNode("normal", cell_no=1)
    for i in range(1, 1101):
        child = TreeNode(f"clone{i}", parent=founder, depth=i, id=i, cell_no=1)
        founder.children.append(child)
        founder = child
    full = integrate_cell_trees(clone, CellTreeConfig(max_node_children=2), SeedSequence(5))
    nodes = validate_tree(full)
    assert len(nodes) == 2202 and max(node.depth for node in nodes) == 1101


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("singleton", "at least two"),
        ("root", "named 'normal'"),
        ("depth", "Invalid parent or depth"),
        ("numeric length", "numeric branch length"),
        ("zero", "positive cell_no"),
        ("boolean count", "positive cell_no"),
        ("source role", "allocated clone founder"),
        ("id", "Invalid clone name or ID"),
    ],
)
def test_rejects_invalid_allocated_skeleton(defect, message):
    clone = _clone_tree()
    if defect == "singleton":
        clone.children.clear()
    elif defect == "root":
        clone.name = "root"
    elif defect == "depth":
        clone.children[1].depth = 5
    elif defect == "numeric length":
        clone.children[0].edge_length = 0.0
    elif defect == "zero":
        clone.cell_no = 0
    elif defect == "boolean count":
        clone.cell_no = True
    elif defect == "source role":
        clone.node_type = "cell_ancestor"
    elif defect == "id":
        clone.id = -1
    with pytest.raises(ValueError, match=message):
        integrate_cell_trees(clone, CellTreeConfig(), SeedSequence(42))


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("role", "founder role or ownership"),
        ("founder ownership", "founder role or ownership"),
        ("missing local root", "exactly one|skeleton"),
        ("duplicate local root", "Cycle or repeated"),
        ("cross-clone", "Cross-clone"),
        ("false observation", "must have role"),
        ("clone count", "observed cells"),
        ("shared list", "share nodes or child lists"),
    ],
)
def test_integrated_validator_rejects_corruption(defect, message):
    clone = _clone_tree()
    source_nodes = validate_tree(clone)
    config = CellTreeConfig(max_node_children=2)
    full = integrate_cell_trees(clone, config, SeedSequence(3))
    local = full.children[-1]
    if defect == "role":
        full.node_type = "cell_ancestor"
    elif defect == "founder ownership":
        full.clone_id = 22
    elif defect == "missing local root":
        full.children.pop()
    elif defect == "duplicate local root":
        full.children.append(local)
    elif defect == "cross-clone":
        local.children[0].clone_id = 2
    elif defect == "false observation":
        local.children[0].node_type = "clone_founder"
    elif defect == "clone count":
        clone.cell_no += 1
        full.cell_no += 1
    elif defect == "shared list":
        leaf = next(node for node in iter_nodes(full) if not node.children)
        leaf.children = clone.children[0].children
    with pytest.raises(ValueError, match=message):
        integration_module._validate_integrated_tree(full, source_nodes, config)


def test_rng_isolation_and_explicit_spawn_keys(monkeypatch):
    clone = _clone_tree()
    config = CellTreeConfig(max_node_children=2)
    parent_seed = SeedSequence(9, spawn_key=(2,))
    parent_seed.spawn(1)
    seed_state = parent_seed.state
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    baseline = integrate_cell_trees(clone, config, parent_seed)
    baseline_locals = {node.id: node.children[-1] for node in validate_tree(baseline) if node.id in (2, 10, 22)}
    for rank, clone_id in enumerate((2, 10, 22)):
        source = next(node for node in iter_nodes(clone) if node.id == clone_id)
        reference = integration_module.generate_cell_tree(
            source.cell_no, config, default_rng(SeedSequence(9, spawn_key=(2, rank))),
        )
        assert _local_signature(baseline_locals[clone_id]) == _local_signature(reference)

    build = integration_module.generate_cell_tree

    def consume_extra(count, params, rng):
        if count == clone.cell_no:
            rng.random(48)
        return build(count, params, rng)

    monkeypatch.setattr(integration_module, "generate_cell_tree", consume_extra)
    changed = integrate_cell_trees(clone, config, parent_seed)
    assert _local_signature(changed.children[0].children[-1]) == _local_signature(baseline_locals[22])
    assert _local_signature(changed.children[1].children[-1]) == _local_signature(baseline_locals[2])
    clone.cell_no += 1
    resized = integrate_cell_trees(clone, config, parent_seed)
    last = resized.children[0].children[-1]
    assert _local_signature(last) == _local_signature(baseline_locals[22])
    assert last.id == baseline_locals[22].id + 2
    assert parent_seed.state == seed_state
    assert random.getstate() == python_state
    new_numpy_state = np.random.get_state()
    np.testing.assert_array_equal(numpy_state[1], new_numpy_state[1])
    assert (numpy_state[0], *numpy_state[2:]) == (new_numpy_state[0], *new_numpy_state[2:])


def test_config_and_sampling_failure_do_not_mutate_source(monkeypatch):
    clone = _clone_tree()
    before = _fields(clone)
    calls = []
    build = integration_module.generate_cell_tree

    def fail_second(count, config, rng):
        calls.append(count)
        if len(calls) == 2:
            raise ValueError("sampling failure")
        return build(count, config, rng)

    monkeypatch.setattr(integration_module, "generate_cell_tree", fail_second)
    with pytest.raises(ValidationError, match="max_node_children"):
        integrate_cell_trees(
            clone, CellTreeConfig().model_copy(update={"max_node_children": 1}), SeedSequence(4),
        )
    assert calls == []
    with pytest.raises(RuntimeError, match=r"clone 'normal' \(ID 10\): sampling failure"):
        integrate_cell_trees(clone, CellTreeConfig(), SeedSequence(4))
    assert calls == [1, 8]
    assert _fields(clone) == before
