"""Adapted from HCDSIM src/hcdsim/beta_splitting_model_tree.py.

Source revision: c0925e771d9075837b9521670b132e61d63071aa.
See LICENSE for the original copyright and permission notice.
"""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from math import floor
from typing import Literal

import numpy as np
from numpy.random import Generator

from ..config import CloneTreeConfig
from ..config.clone_tree import _check_proportion_names, _checked_proportion_fractions


@dataclass(eq=False)
class TreeNode:
    """A clone founder or local cell lineage node with ordered children."""

    name: str
    parent: "TreeNode | None" = field(default=None, repr=False)
    children: list["TreeNode"] = field(default_factory=list, repr=False)
    depth: int = 0
    cell_no: int = 0
    id: int = 0
    interval: tuple[float, float] = (0.0, 1.0)
    edge_length: float | None = None
    node_type: Literal["clone_founder", "cell_ancestor", "observed_cell"] = "clone_founder"
    clone_id: int | None = None


def iter_nodes(root: TreeNode) -> Iterator[TreeNode]:
    """Visit nodes in breadth-first order on a valid tree."""
    queue = deque([root])
    while queue:
        node = queue.popleft()
        yield node
        queue.extend(node.children)


def update_depths(root: TreeNode) -> None:
    """Set depths using parent links in a connected tree."""
    for node in iter_nodes(root):
        node.depth = 0 if node.parent is None else node.parent.depth + 1


def validate_tree(root: TreeNode) -> list[TreeNode]:
    """Check tree invariants and return the nodes in breadth-first order."""
    queue = deque([(root, None, 0)])
    visited = set()
    names = set()
    ids = set()
    nodes = []
    while queue:
        node, parent, depth = queue.popleft()
        if not isinstance(node, TreeNode):
            raise TypeError("Tree contains an object that is not a TreeNode")
        if node in visited:
            raise ValueError(f"Cycle or repeated node attachment at {node.name!r}")
        if node.parent is not parent or node.depth != depth:
            raise ValueError(f"Invalid parent or depth for node {node.name!r}")
        if not node.name or node.name in names:
            raise ValueError(f"Empty or duplicate node name {node.name!r}")
        if node.id in ids:
            raise ValueError(f"Duplicate node ID {node.id}")
        visited.add(node)
        names.add(node.name)
        ids.add(node.id)
        nodes.append(node)
        queue.extend((child, node, depth + 1) for child in node.children)
    return nodes


def generate_beta_splits(n_splits: int, alpha: float, beta: float, rng: Generator) -> list[float]:
    """Draw independent Beta split positions."""
    return rng.beta(alpha, beta, n_splits).tolist()


def determine_num_children(max_children: int, rng: Generator) -> int:
    """Sample the original shifted geometric child count, capped at max_children."""
    if max_children <= 2:
        return 2
    return min(2 + int(rng.geometric(0.5)) - 1, max_children)


def build_tree_beta_splitting(
    num_clones: int, alpha: float, beta: float, max_children: int, rng: Generator
) -> TreeNode:
    """Build one candidate with num_clones nodes in addition to normal."""
    root = TreeNode("normal")
    if num_clones == 0:
        return root

    leaves = [root]
    node_id = 0
    while node_id < num_clones:
        leaf_idx = 0
        if len(leaves) > 1:
            selection_prob = rng.beta(alpha, beta)
            leaf_idx = min(int(selection_prob * len(leaves)), len(leaves) - 1)
        parent = leaves.pop(leaf_idx)

        remaining = num_clones - node_id
        num_children = min(determine_num_children(max_children, rng), remaining)
        # Even the final single child uses a binary split of the interval.
        num_children = max(2, num_children)
        if num_children == 2:
            split_points = [rng.beta(alpha, beta)]
        else:
            split_points = sorted(generate_beta_splits(num_children - 1, alpha, beta, rng))

        start, end = parent.interval
        boundaries = [start, *(start + split * (end - start) for split in split_points), end]
        for i in range(min(num_children, remaining)):
            node_id += 1
            child = TreeNode(
                f"clone{node_id}",
                parent=parent,
                id=node_id,
                interval=(boundaries[i], boundaries[i + 1]),
            )
            parent.children.append(child)
            leaves.append(child)

    update_depths(root)
    return root


def _pruning_candidates(nodes: list[TreeNode], balance_factor: float) -> list[TreeNode]:
    if balance_factor <= 0 or len(nodes) <= 2:
        return []
    depths = [node.depth for node in nodes]
    threshold = np.mean(depths) + np.std(depths) * (1 / (balance_factor + 0.01))
    return [
        node for node in nodes
        if not node.children
        and node.depth > threshold
        and node.parent is not None
        and len(node.parent.children) > 1
    ]


def evaluate_tree_balance(root: TreeNode, balance_factor: float) -> int:
    """Count leaves of a valid tree that meet the original pruning criterion."""
    if balance_factor <= 0 or not root.children:
        return 0
    return len(_pruning_candidates(list(iter_nodes(root)), balance_factor))


def balance_tree(root: TreeNode, balance_factor: float) -> None:
    """Batch-prune deep leaves qualifying under the original depth threshold."""
    if balance_factor <= 0 or not root.children:
        return
    nodes = list(iter_nodes(root))
    if len(nodes) <= 2:
        return

    for node in _pruning_candidates(nodes, balance_factor):
        parent = node.parent
        assert parent is not None
        parent.children.remove(node)
        node.parent = None
    update_depths(root)


@dataclass(frozen=True)
class _CandidateSelection:
    candidate_attempts: int
    selected_candidate_index: int
    pruning_candidate_count: int
    tree_depth_diff: int


def _generate_tree_beta(
    config: CloneTreeConfig, rng: Generator
) -> tuple[TreeNode, _CandidateSelection]:
    """Select a complete topology and retain its score and search statistics."""
    num_clones = config.clone_no - 1
    build_args = (num_clones, config.tree_alpha, config.tree_beta, config.max_node_children, rng)
    best_tree = None
    best_score = None
    best_index = 0
    for attempt in range(1, 21):
        root = build_tree_beta_splitting(*build_args)
        try:
            nodes = validate_tree(root)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid random tree candidate {attempt}: {exc}") from exc
        if len(nodes) != config.clone_no:
            raise ValueError(
                f"Random tree candidate {attempt} has {len(nodes)} nodes, "
                f"expected {config.clone_no} including normal"
            )
        if root.name != "normal":
            raise ValueError(f"Random tree candidate {attempt} must have a root named 'normal'")
        if any(len(node.children) > config.max_node_children for node in nodes):
            raise ValueError(
                f"Random tree candidate {attempt} exceeds max_node_children "
                f"({config.max_node_children})"
            )

        actual_depth = max(node.depth for node in nodes)
        depth_diff = abs(actual_depth - config.max_tree_depth)
        pruning_count = len(_pruning_candidates(nodes, config.tree_balance_factor))
        score = (pruning_count, depth_diff)
        if best_score is None or score < best_score:
            best_score = score
            best_tree = root
            best_index = attempt
        if pruning_count == 0 and depth_diff <= config.tree_depth_sigma:
            break

    assert best_tree is not None and best_score is not None
    return best_tree, _CandidateSelection(attempt, best_index, *best_score)


def generate_tree_beta(config: CloneTreeConfig, rng: Generator) -> TreeNode:
    """Select a complete topology by pruning candidate count, then depth difference."""
    root, _ = _generate_tree_beta(config, rng)
    return root


def _assign_cells(nodes: list[TreeNode], config: CloneTreeConfig) -> dict[str, Fraction]:
    """Allocate cells on validated nodes and return the exact target proportions."""
    if config.cell_no < len(nodes):
        tree_kind = "external" if config.tree_newick is not None else "random"
        raise ValueError(
            f"cell_no ({config.cell_no}) must be at least the number of "
            f"nodes in the {tree_kind} tree ({len(nodes)})"
        )
    if config.clone_proportions is None:
        proportions = [Fraction(1, len(nodes))] * len(nodes)
    else:
        specified = _checked_proportion_fractions(config.clone_proportions)
        _check_proportion_names(set(specified), {node.name for node in nodes})
        total = sum(specified.values())
        proportions = [specified[node.name] / total for node in nodes]

    quotas = [config.cell_no * proportion for proportion in proportions]
    counts = [floor(quota) for quota in quotas]
    remainders = [quota - count for quota, count in zip(quotas, counts, strict=True)]
    remaining = config.cell_no - sum(counts)
    if not 0 <= remaining < len(nodes):
        raise RuntimeError("Largest remainder allocation produced an invalid remainder count")

    order = sorted(range(len(nodes)), key=lambda i: (-remainders[i], nodes[i].id))
    for i in order[:remaining]:
        counts[i] += 1
    if sum(counts) != config.cell_no:
        raise RuntimeError("Largest remainder allocation did not preserve cell_no")
    empty = [node.name for node, count in zip(nodes, counts, strict=True) if count == 0]
    if empty:
        raise ValueError(
            f"Zero observed cells allocated to {empty!r} with cell_no={config.cell_no} and "
            f"clone_proportions={config.clone_proportions!r}. Adjust the proportions or increase cell_no."
        )

    for node, count in zip(nodes, counts, strict=True):
        node.cell_no = count
    return {node.name: proportion for node, proportion in zip(nodes, proportions, strict=True)}


def assign_cells_to_all_nodes(root: TreeNode, config: CloneTreeConfig) -> None:
    """Assign positive observed cell counts using the largest remainder method."""
    nodes = validate_tree(root)
    if config.tree_newick is None and len(nodes) != config.clone_no:
        raise ValueError(f"Random tree has {len(nodes)} nodes, expected {config.clone_no} including normal")
    _assign_cells(nodes, config)
