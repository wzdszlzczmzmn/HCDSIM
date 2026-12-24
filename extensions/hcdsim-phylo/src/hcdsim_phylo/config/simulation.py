from pydantic import Field

from .base import BaseConfig
from .cell_tree import CellTreeConfig
from .clone_tree import CloneTreeConfig
from .output import OutputConfig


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
