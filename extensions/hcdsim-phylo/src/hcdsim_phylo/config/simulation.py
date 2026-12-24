from pydantic import Field

from .base import BaseConfig
from .clone_tree import CloneTreeConfig
from .output import OutputConfig


class SimulationConfig(BaseConfig):
    """Validated input configuration for a single simulation."""

    output: OutputConfig = Field(default_factory=OutputConfig)
    clone_tree: CloneTreeConfig = Field(default_factory=CloneTreeConfig)
    random_seed: int | None = Field(default=None, strict=True, ge=0)
