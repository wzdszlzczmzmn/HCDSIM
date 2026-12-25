from typing import Literal, get_args

from pydantic import Field, model_validator

from .base import BaseConfig
from .cell_tree import CellTreeConfig
from .clone_tree import CloneTreeConfig
from .cna_event import CellCNAEventConfig, CNAEventConfig
from .cna_state import CNAStateConfig
from .genome import GenomeConfig
from .output import OutputConfig

FullTreeLabelMode = Literal["all", "clone", "none"]
FULL_TREE_LABEL_MODES = get_args(FullTreeLabelMode)
DEFAULT_FULL_TREE_LABEL_MODE: FullTreeLabelMode = "clone"


class SimulationConfig(BaseConfig):
    """Validated input configuration for a single simulation."""

    output: OutputConfig = Field(default_factory=OutputConfig)
    clone_tree: CloneTreeConfig = Field(default_factory=CloneTreeConfig)
    random_seed: int | None = Field(default=None, strict=True, ge=0)


class CellTreeSimulationConfig(BaseConfig):
    """Validated settings for clone allocation and full cell tree integration."""

    output: OutputConfig = Field(default_factory=OutputConfig)
    clone_tree: CloneTreeConfig = Field(default_factory=CloneTreeConfig)
    cell_tree: CellTreeConfig = Field(default_factory=CellTreeConfig)
    random_seed: int | None = Field(default=None, strict=True, ge=0)
    render_full_tree_pdf: bool = Field(default=False, strict=True)
    full_tree_label_mode: FullTreeLabelMode = Field(default=DEFAULT_FULL_TREE_LABEL_MODE)


class GenomeInitializationConfig(BaseConfig):
    """Validated inputs for standalone genome and normal CN initialization."""

    output: OutputConfig = Field(default_factory=OutputConfig)
    genome: GenomeConfig
    cna_state: CNAStateConfig = Field(default_factory=CNAStateConfig)
    random_seed: int | None = Field(default=None, strict=True, ge=0)


def _check_clone_cna_parameters(
    event: CNAEventConfig, state: CNAStateConfig, chromosome_count: int,
) -> None:
    if event.chrom_cna_no > chromosome_count:
        raise ValueError("chrom_cna_no exceeds the number of reference chromosomes")
    if event.wgd:
        if state.max_cna_value < 4:
            raise ValueError("WGD requires max_cna_value >= 4")
        if event.max_ploidy is not None:
            copies = event.max_ploidy // 2
            if copies < 2 or 2 * copies > state.max_cna_value:
                raise ValueError("Initial WGD copy numbers are incompatible with max_cna_value")


class CloneCNASimulationConfig(BaseConfig):
    """Inputs for one clone tree, reference genome and round of CNA evolution."""

    output: OutputConfig = Field(default_factory=OutputConfig)
    clone_tree: CloneTreeConfig = Field(default_factory=CloneTreeConfig)
    genome: GenomeConfig
    cna_state: CNAStateConfig = Field(default_factory=CNAStateConfig)
    clone_cna: CNAEventConfig = Field(default_factory=CNAEventConfig)
    random_seed: int | None = Field(default=None, strict=True, ge=0)

    @model_validator(mode="after")
    def _validate_clone_cna_parameters(self) -> "CloneCNASimulationConfig":
        _check_clone_cna_parameters(self.clone_cna, self.cna_state, len(self.genome.chromosomes))
        return self


class CNASimulationConfig(CloneCNASimulationConfig):
    """Inputs for clone and cell CNA evolution on one shared tree and genome."""

    cell_tree: CellTreeConfig = Field(default_factory=CellTreeConfig)
    cell_cna: CellCNAEventConfig = Field(default_factory=CellCNAEventConfig)
    mirror_retry: bool = Field(default=True, strict=True)
    write_ancestor_cn: bool = Field(default=True, strict=True)
    write_haplotype_fasta: bool = Field(default=False, strict=True)
    render_full_tree_pdf: bool = Field(default=False, strict=True)
    full_tree_label_mode: FullTreeLabelMode = Field(default=DEFAULT_FULL_TREE_LABEL_MODE)
