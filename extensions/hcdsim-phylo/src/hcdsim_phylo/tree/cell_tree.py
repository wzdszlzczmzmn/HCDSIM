"""Extend the migrated HCDSIM Beta Splitting mechanism with exact leaf counts.

Leaf selection, child-count sampling and interval splits follow the extension's
clone_tree.py, adapted from HCDSIM src/hcdsim/beta_splitting_model_tree.py at
c0925e771d9075837b9521670b132e61d63071aa. See LICENSE for attribution.
"""

from numpy.random import Generator

from ..config import CellTreeConfig
from .clone_tree import (
    TreeNode,
    determine_num_children,
    generate_beta_splits,
    iter_nodes,
    update_depths,
    validate_tree,
)


def _validate_cell_tree(root: TreeNode, num_cells: int, max_children: int) -> None:
    nodes = validate_tree(root)
    if root.interval != (0.0, 1.0):
        raise ValueError("Local cell tree root interval must be (0.0, 1.0)")

    leaf_count = 0
    for node in nodes:
        if node.cell_no != 0 or node.clone_id is not None or node.edge_length is not None:
            raise ValueError(f"Invalid cell_no, clone_id or edge_length for local node {node.name!r}")
        start, end = node.interval
        if not 0 <= start <= end <= 1:
            raise ValueError(f"Invalid interval for local node {node.name!r}: {node.interval!r}")

        degree = len(node.children)
        expected_type = "cell_ancestor" if degree else "observed_cell"
        if node.node_type != expected_type:
            raise ValueError(f"Local node {node.name!r} must have node_type {expected_type!r}")
        if not degree:
            leaf_count += 1
            continue
        if not 2 <= degree <= max_children:
            raise ValueError(f"Local node {node.name!r} has {degree} children, expected 2 to {max_children}")

        boundary = start
        for child in node.children:
            if child.interval[0] != boundary:
                raise ValueError(f"Child intervals do not partition local node {node.name!r}")
            boundary = child.interval[1]
        if boundary != end:
            raise ValueError(f"Child intervals do not partition local node {node.name!r}")

    if leaf_count != num_cells:
        raise ValueError(f"Local cell tree has {leaf_count} observed leaves, expected {num_cells}")
    min_internal = (num_cells + max_children - 3) // (max_children - 1)
    if not num_cells + min_internal <= len(nodes) <= 2 * num_cells - 1:
        raise ValueError(f"Local cell tree has {len(nodes)} nodes outside its theoretical bounds")


def generate_cell_tree(num_cells: int, config: CellTreeConfig, rng: Generator) -> TreeNode:
    """Generate a local tree with exactly num_cells observed leaves using rng."""
    if type(num_cells) is not int:
        raise TypeError("num_cells must be a Python int")
    if num_cells < 1:
        raise ValueError("num_cells must be at least 1")
    if not isinstance(config, CellTreeConfig):
        raise TypeError("config must be a CellTreeConfig")
    config = CellTreeConfig.model_validate(config.model_dump(mode="python", warnings=False))
    alpha, beta = config.tree_alpha, config.tree_beta
    max_children = config.max_node_children

    root = TreeNode("cell_node0")
    leaves = [root]
    next_id = 1
    while len(leaves) < num_cells:
        leaf_count = len(leaves)
        index = 0
        if leaf_count > 1:
            selection = rng.beta(alpha, beta)
            if not 0 <= selection <= 1:
                raise ValueError(f"Invalid Beta leaf selection draw: {selection!r}")
            index = min(int(selection * leaf_count), leaf_count - 1)
        parent = leaves.pop(index)

        sampled_children = determine_num_children(max_children, rng)
        if not 2 <= sampled_children <= max_children:
            raise ValueError(f"Invalid sampled child count: {sampled_children!r}")
        degree = min(sampled_children, num_cells - leaf_count + 1)
        splits = (
            [rng.beta(alpha, beta)] if degree == 2 else generate_beta_splits(degree - 1, alpha, beta, rng)
        )
        if len(splits) != degree - 1 or any(not 0 <= split <= 1 for split in splits):
            raise ValueError(f"Invalid Beta split draws for {degree} children: {splits!r}")

        start, end = parent.interval
        boundaries = [start, *(start + split * (end - start) for split in sorted(splits)), end]
        for i in range(degree):
            child = TreeNode(
                f"cell_node{next_id}", parent=parent, id=next_id,
                interval=(boundaries[i], boundaries[i + 1]),
            )
            parent.children.append(child)
            leaves.append(child)
            next_id += 1

    update_depths(root)
    for node in iter_nodes(root):
        node.node_type = "cell_ancestor" if node.children else "observed_cell"
    _validate_cell_tree(root, num_cells, max_children)
    return root
