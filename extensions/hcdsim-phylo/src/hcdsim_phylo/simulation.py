"""Run clone tree simulations."""

import hashlib
import json
import logging
import platform
import secrets

import numpy as np
from numpy.random import Generator, SeedSequence

from . import __version__
from .config import CloneTreeConfig, SimulationConfig
from .log_config import cleanup_logging, configure_logging
from .paths import OutputPaths, initialize_output, save_config
from .tree.clone_tree import (
    TreeNode,
    _assign_cells,
    _generate_tree_beta,
    validate_tree,
)
from .tree.io import (
    load_tree_from_newick,
    tree_to_newick,
    write_clone_nodes,
)
from .tree.visualization import draw_tree_to_pdf

logger = logging.getLogger(__name__)
_TREE_SELECTION_STRATEGY = "non_destructive_balance_v1"
_BRANCH_LENGTH_STRATEGY = "topology_only"
_CELL_ALLOCATION_STRATEGY = "largest_remainder_v1"


def _prepare_clone_tree(
    clone_config: CloneTreeConfig, topology_rng: Generator, requested_seed: int | None, effective_seed: int,
) -> tuple[TreeNode, dict[str, object]]:
    tree_source = "random" if clone_config.tree_newick is None else "newick"
    logger.info("Tree source: %s. Effective random seed: %d", tree_source, effective_seed)
    source_tree_sha256 = None
    selection = None
    if clone_config.tree_newick is None:
        root, selection = _generate_tree_beta(clone_config, topology_rng)
    else:
        logger.info("Reading external Newick tree from %s", clone_config.tree_newick)
        source_bytes = clone_config.tree_newick.read_bytes()
        source_tree_sha256 = hashlib.sha256(source_bytes).hexdigest()
        root = load_tree_from_newick(source_bytes.decode("utf-8-sig"))

    nodes = validate_tree(root)
    actual_clone_no = len(nodes)
    actual_depth = max(node.depth for node in nodes)
    if tree_source == "random" and actual_clone_no != clone_config.clone_no:
        raise ValueError(
            f"Selected random tree has {actual_clone_no} nodes, "
            f"expected {clone_config.clone_no} including normal"
        )
    selection_metadata = dict.fromkeys((
        "tree_selection_strategy", "candidate_attempts", "selected_candidate_index",
        "pruning_candidate_count", "tree_depth_diff", "depth_target_met", "balance_criterion_met",
    ))
    if selection is not None:
        depth_target_met = selection.tree_depth_diff <= clone_config.tree_depth_sigma
        balance_criterion_met = None
        if clone_config.tree_balance_factor > 0:
            balance_criterion_met = selection.pruning_candidate_count == 0
        selection_metadata.update(
            tree_selection_strategy=_TREE_SELECTION_STRATEGY,
            candidate_attempts=selection.candidate_attempts,
            selected_candidate_index=selection.selected_candidate_index,
            pruning_candidate_count=selection.pruning_candidate_count,
            tree_depth_diff=selection.tree_depth_diff,
            depth_target_met=depth_target_met,
            balance_criterion_met=balance_criterion_met,
        )
        logger.info(
            "Strategy %s selected candidate %d of %d. Clones: %d/%d including normal. "
            "Actual/target depth: %d/%d. Pruning candidates: %d. "
            "Depth target met: %s. Balance criterion met: %s",
            _TREE_SELECTION_STRATEGY,
            selection.selected_candidate_index,
            selection.candidate_attempts,
            actual_clone_no,
            clone_config.clone_no,
            actual_depth,
            clone_config.max_tree_depth,
            selection.pruning_candidate_count,
            depth_target_met,
            balance_criterion_met if balance_criterion_met is not None else "disabled",
        )
        if not depth_target_met:
            logger.warning(
                "Tree depth difference %d exceeds tolerance %g",
                selection.tree_depth_diff, clone_config.tree_depth_sigma,
            )
        if balance_criterion_met is False:
            logger.warning(
                "Selected tree has %d leaves meeting the original pruning criterion",
                selection.pruning_candidate_count,
            )

    if tree_source == "newick":
        logger.info("Clearing branch lengths from the validated external Newick tree")
        for node in nodes:
            node.edge_length = None
    if any(node.edge_length is not None for node in nodes):
        raise RuntimeError("Simulated clone trees must have no numeric branch lengths")
    logger.info("Branch length strategy: %s", _BRANCH_LENGTH_STRATEGY)

    proportion_source = "uniform" if clone_config.clone_proportions is None else "user_defined"
    logger.info(
        "Allocating %d observed cells to %d clones using %s with %s proportions",
        clone_config.cell_no, actual_clone_no, _CELL_ALLOCATION_STRATEGY, proportion_source,
    )
    effective_proportions = _assign_cells(nodes, clone_config)
    cell_counts = {node.name: node.cell_no for node in nodes}
    actual_cell_no = sum(cell_counts.values())
    if actual_cell_no != clone_config.cell_no or any(
        type(count) is not int or count < 1 for count in cell_counts.values()
    ):
        raise RuntimeError("Cell allocation must preserve cell_no with at least one cell per clone")
    logger.info(
        "Allocated %d observed cells. Every clone has at least one cell",
        actual_cell_no,
    )

    metadata = {
        "tree_source": tree_source,
        "requested_random_seed": requested_seed,
        "effective_random_seed": effective_seed,
        "requested_clone_no": clone_config.clone_no,
        "actual_clone_no": actual_clone_no,
        "target_tree_depth": clone_config.max_tree_depth,
        "actual_tree_depth": actual_depth,
        "requested_cell_no": clone_config.cell_no,
        "actual_cell_no": actual_cell_no,
        "zero_cell_clone_no": 0,
        "branch_length_strategy": _BRANCH_LENGTH_STRATEGY,
        "cell_allocation_strategy": _CELL_ALLOCATION_STRATEGY,
        "clone_proportion_source": proportion_source,
        "effective_clone_proportions": {
            name: float(proportion) for name, proportion in effective_proportions.items()
        },
        "clone_cell_counts": cell_counts,
        "numpy_version": np.__version__,
        "bit_generator": type(topology_rng.bit_generator).__name__,
        "python_version": platform.python_version(),
        "hcdsim_phylo_version": __version__,
        "source_tree_sha256": source_tree_sha256,
        **selection_metadata,
    }
    return root, metadata


def _write_clone_outputs(root: TreeNode, paths: OutputPaths) -> None:
    logger.info("Writing Newick tree to %s", paths.clone_tree_file)
    with paths.clone_tree_file.open("x", encoding="utf-8") as handle:
        handle.write(tree_to_newick(root) + "\n")
    logger.info("Writing clone counts to %s", paths.clone_nodes_file)
    write_clone_nodes(root, paths.clone_nodes_file)
    logger.info("Drawing clone tree PDF to %s", paths.clone_tree_pdf)
    draw_tree_to_pdf(root, paths.clone_tree_pdf)


def simulate_clone_tree(config: SimulationConfig) -> TreeNode:
    """Generate or load a clone tree, allocate cells and save a single run."""
    config = SimulationConfig.model_validate(config.model_dump(mode="python", warnings=False))
    paths = initialize_output(config.output.outdir)
    configure_logging(paths.log_file)
    try:
        logger.info("Saving input configuration to %s", paths.config_file)
        save_config(config, paths.config_file)
        effective_seed = config.random_seed if config.random_seed is not None else secrets.randbits(128)
        topology_seed, = SeedSequence(effective_seed).spawn(1)
        clone_root, metadata = _prepare_clone_tree(
            config.clone_tree, np.random.default_rng(topology_seed), config.random_seed, effective_seed,
        )

        _write_clone_outputs(clone_root, paths)
        logger.info("Writing run metadata to %s", paths.metadata_file)
        with paths.metadata_file.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        logger.info("Clone tree simulation complete")
        return clone_root
    except Exception:
        logger.exception("Clone tree simulation failed")
        raise
    finally:
        cleanup_logging()
