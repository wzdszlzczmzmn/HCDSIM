"""Attach independent local cell trees to a copy of an allocated clone tree."""

from collections import Counter
from dataclasses import dataclass, replace

from numpy.random import SeedSequence, default_rng

from ..config import CellTreeConfig
from .cell_tree import generate_cell_tree
from .clone_tree import TreeNode, iter_nodes, update_depths, validate_tree


@dataclass(frozen=True)
class _LocalStreams:
    spawn_keys: dict[int, tuple[int, ...]]
    bit_generator: str


def _validate_local_node(node: TreeNode, max_children: int | None = None) -> None:
    if node.cell_no != 0:
        raise ValueError(f"Local node {node.name!r} must have cell_no=0")
    start, end = node.interval
    if not 0 <= start <= end <= 1:
        raise ValueError(f"Invalid interval on local node {node.name!r}")
    degree = len(node.children)
    expected_role = "cell_ancestor" if degree else "observed_cell"
    if node.node_type != expected_role:
        raise ValueError(f"Local node {node.name!r} must have role {expected_role!r}")
    if not degree:
        return
    if degree < 2 or (max_children is not None and degree > max_children):
        bounds = "at least 2" if max_children is None else f"2 to {max_children}"
        raise ValueError(f"Local node {node.name!r} must have {bounds} children")
    boundary = start
    for child in node.children:
        if child.interval[0] != boundary:
            raise ValueError(f"Child intervals do not partition local node {node.name!r}")
        boundary = child.interval[1]
    if boundary != end:
        raise ValueError(f"Child intervals do not partition local node {node.name!r}")


def _validate_founder(source: TreeNode, founder: TreeNode) -> None:
    if founder.node_type != "clone_founder" or founder.clone_id != founder.id:
        raise ValueError(f"Invalid clone founder role or ownership for {source.name!r}")
    if (founder.name, founder.cell_no, founder.interval) != (source.name, source.cell_no, source.interval):
        raise ValueError(f"Clone founder attributes changed for {source.name!r}")
    if len(founder.children) != len(source.children) + 1:
        raise ValueError(f"Expected exactly one local root attached to {source.name!r}")
    parent_id = founder.parent.id if founder.parent is not None else None
    original_parent_id = source.parent.id if source.parent is not None else None
    if parent_id != original_parent_id or [child.id for child in founder.children[:-1]] != [
        child.id for child in source.children
    ]:
        raise ValueError(f"Clone skeleton edges or child order changed for {source.name!r}")
    local_root = founder.children[-1]
    if (
        local_root.node_type == "clone_founder"
        or local_root.clone_id != source.id
        or local_root.interval != (0.0, 1.0)
    ):
        raise ValueError(f"Invalid local root attached to clone {source.name!r}")


def _validate_integrated_tree(full_root: TreeNode, sources: list[TreeNode], config: CellTreeConfig) -> None:
    nodes = validate_tree(full_root)
    by_id = {node.id: node for node in nodes}
    source_by_id = {node.id: node for node in sources}
    source_child_lists = {id(node.children) for node in sources}
    if full_root.id != sources[0].id or not source_by_id.keys() <= by_id.keys():
        raise ValueError("Full tree must preserve its clone root and all clone IDs")
    if set(sources).intersection(nodes) or any(id(node.children) in source_child_lists for node in nodes):
        raise ValueError("Full tree must not share nodes or child lists with the clone tree")
    if any(type(node.id) is not int for node in nodes):
        raise ValueError("Full tree node IDs must be Python integers")

    for source in sources:
        _validate_founder(source, by_id[source.id])

    local_ids = by_id.keys() - source_by_id.keys()
    first_local_id = max(source_by_id) + 1
    if local_ids != set(range(first_local_id, first_local_id + len(local_ids))):
        raise ValueError("Local node IDs must be consecutive and greater than all clone IDs")

    observed = Counter()
    local_sizes = Counter()
    for node in nodes:
        if node.edge_length is not None:
            raise ValueError(f"Numeric branch length on full tree node {node.name!r}")
        if node.id in source_by_id:
            continue
        parent = node.parent
        if type(node.clone_id) is not int or node.clone_id not in source_by_id:
            raise ValueError(f"Invalid clone ID on local node {node.name!r}")
        if parent is None or parent.clone_id != node.clone_id:
            raise ValueError(f"Cross-clone or missing parent on local node {node.name!r}")
        _validate_local_node(node, config.max_node_children)
        local_sizes[node.clone_id] += 1
        observed[node.clone_id] += not node.children

    total_cells = sum(source.cell_no for source in sources)
    max_children = config.max_node_children
    for source in sources:
        count = source.cell_no
        if observed[source.id] != count:
            raise ValueError(f"Expected {count} observed cells in {source.name!r}, got {observed[source.id]}")
        min_internal = (count + max_children - 3) // (max_children - 1)
        if not count + min_internal <= local_sizes[source.id] <= 2 * count - 1:
            raise ValueError(f"Local node count is outside theoretical bounds for {source.name!r}")
    if not len(sources) + total_cells <= len(nodes) <= 2 * total_cells:
        raise ValueError("Full tree node count is outside theoretical bounds")
    if max_children == 2 and len(nodes) != 2 * total_cells:
        raise ValueError("Binary local trees must yield exactly 2N full tree nodes")


def _integrate_cell_trees(
    clone_root: TreeNode, config: CellTreeConfig, local_seed_sequence: SeedSequence,
) -> tuple[TreeNode, _LocalStreams]:
    sources = validate_tree(clone_root)
    if len(sources) < 2 or clone_root.name != "normal":
        raise ValueError("Expected at least two clone founders with a root named 'normal'")
    for node in sources:
        if not isinstance(node.name, str) or type(node.id) is not int or node.id < 0:
            raise ValueError(f"Invalid clone name or ID for {node.name!r}")
        if node.node_type != "clone_founder" or type(node.cell_no) is not int or node.cell_no < 1:
            raise ValueError(f"Expected an allocated clone founder with positive cell_no at {node.name!r}")
        if node.edge_length is not None:
            raise ValueError(f"Expected no numeric branch length on clone {node.name!r}")
    if not isinstance(config, CellTreeConfig):
        raise TypeError("config must be a CellTreeConfig")
    if not isinstance(local_seed_sequence, SeedSequence):
        raise TypeError("local_seed_sequence must be a numpy.random.SeedSequence")
    config = CellTreeConfig.model_validate(config.model_dump(mode="python", warnings=False))

    copies = {node.id: replace(node, parent=None, children=[], clone_id=node.id) for node in sources}
    for source in sources:
        founder = copies[source.id]
        founder.children.extend(copies[child.id] for child in source.children)
        for child in founder.children:
            child.parent = founder

    taken = {source.name for source in sources}
    next_id = max(copies) + 1
    spawn_keys = {}
    for ordinal, clone_id in enumerate(sorted(copies)):
        founder = copies[clone_id]
        spawn_key = (*local_seed_sequence.spawn_key, ordinal)
        seed = SeedSequence(local_seed_sequence.entropy, spawn_key=spawn_key, pool_size=local_seed_sequence.pool_size)
        rng = default_rng(seed)
        spawn_keys[clone_id] = spawn_key
        try:
            local_root = generate_cell_tree(founder.cell_no, config, rng)
        except Exception as exc:
            raise RuntimeError(f"Local tree generation failed for clone {founder.name!r} (ID {clone_id}): {exc}") from exc

        next_suffix = {"cell": 1, "ancestor": 1}
        for node in sorted(iter_nodes(local_root), key=lambda node: node.id):
            role = "cell" if node.node_type == "observed_cell" else "ancestor"
            suffix = next_suffix[role]
            name = f"{founder.name}_{role}{suffix}"
            while name in taken:
                suffix += 1
                name = f"{founder.name}_{role}{suffix}"
            taken.add(name)
            next_suffix[role] = suffix + 1
            node.id = next_id
            next_id += 1
            node.clone_id = clone_id
            node.name = name
        local_root.parent = founder
        founder.children.append(local_root)

    full_root = copies[clone_root.id]
    update_depths(full_root)
    _validate_integrated_tree(full_root, sources, config)
    return full_root, _LocalStreams(spawn_keys, type(rng.bit_generator).__name__)


def integrate_cell_trees(
    clone_root: TreeNode, config: CellTreeConfig, local_seed_sequence: SeedSequence,
) -> TreeNode:
    """Copy an allocated clone tree and attach one independently sampled local tree per clone."""
    root, _ = _integrate_cell_trees(clone_root, config, local_seed_sequence)
    return root
