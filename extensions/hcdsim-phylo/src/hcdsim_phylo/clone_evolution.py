"""CNA scheduling adapted from HCDSIM src/hcdsim/main.py:620–1416.

Source revision: c0925e771d9075837b9521670b132e61d63071aa.
See the package LICENSE for the original copyright and permission notice.
"""

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from .config import CNAEventConfig, CNAStateConfig
from .config.simulation import _check_clone_cna_parameters
from .events import (
    CNAStatus,
    initialize_wgd,
    is_wgd_lineage,
    simulate_ordinary_clone_cnas,
    simulate_post_wgd_clone_cnas,
)
from .events.cna import _check_reference
from .events.placement import _check_layout
from .genome.layout import GenomeLayout
from .genome.state import validate_cn_state
from .tree.clone_tree import TreeNode, validate_tree

COORDINATE_COLUMNS = ("Chromosome", "Start", "End")


@dataclass
class CloneCNAState:
    """Independent clone CN, local labels and changes on its incoming edge."""

    cn: np.ndarray
    cna_status: list[CNAStatus] | None
    changes: list[list[str]]


def _validate_clone_cna_tree(root: TreeNode) -> list[TreeNode]:
    nodes = validate_tree(root)
    if root.name != "normal" or len(nodes) < 2:
        raise ValueError("Clone CNA requires a normal root and at least one tumor clone")
    for node in nodes:
        if not isinstance(node.name, str):
            raise ValueError(f"Clone name must be a string, got {node.name!r}")  # noqa: TRY004 (invalid tree field)
        if node.name in COORDINATE_COLUMNS:
            raise ValueError(f"Clone name {node.name!r} conflicts with a CNA matrix coordinate column")
        if (node.node_type != "clone_founder" or type(node.id) is not int
                or (node.clone_id is not None and node.clone_id != node.id)):
            raise ValueError(f"Invalid clone founder identity for {node.name!r}")
        if node.edge_length is not None or type(node.cell_no) is not int or node.cell_no < 1:
            raise ValueError(f"Expected a prepared clone node with a positive quota and no branch length: {node.name!r}")
    return nodes


def simulate_clone_cna_states(
    root: TreeNode,
    layout: GenomeLayout,
    normal_cn: np.ndarray,
    reference_heterozygous: np.ndarray,
    event_config: CNAEventConfig,
    state_config: CNAStateConfig,
    rng: Generator,
) -> dict[int, CloneCNAState]:
    """Simulate one round in BFS order with an explicit, shared event RNG."""
    nodes = _validate_clone_cna_tree(root)
    event_config = CNAEventConfig.model_validate(event_config.model_dump(mode="python", warnings=False))
    chromosomes = _check_layout(layout)
    _check_clone_cna_parameters(event_config, state_config, len(chromosomes))
    _check_reference(layout, reference_heterozygous)
    validate_cn_state(normal_cn, layout.n_bins, state_config.max_cna_value)
    if np.any(normal_cn != 1):
        raise ValueError("normal_cn must be diploid in every bin")

    states = {root.id: CloneCNAState(normal_cn.copy(), None, [])}
    wgd_node = root.children[0] if event_config.wgd else None
    for node in nodes[1:]:
        parent = node.parent
        assert parent is not None  # validate_tree checked every parent link.
        prior = states[parent.id]
        identities = (parent.name, node.name)
        if node is wgd_node:
            result = initialize_wgd(
                layout, prior.cn, event_config, state_config, rng, identities=identities,
            )
        elif prior.cna_status is not None and is_wgd_lineage(prior.cna_status):
            result = simulate_post_wgd_clone_cnas(
                layout, prior.cn, prior.cna_status, event_config, state_config, rng,
                identities=identities, probability=0.1 * event_config.cna_prob,
            )
        else:
            result = simulate_ordinary_clone_cnas(
                layout, prior.cn, reference_heterozygous, event_config, state_config, rng,
                identities=identities, parent_status=prior.cna_status,
            )
        states[node.id] = CloneCNAState(*result)
    return states
