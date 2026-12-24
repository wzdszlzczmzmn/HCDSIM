"""Shared constraints for haplotype-specific copy numbers."""

from pydantic import Field

from ..genome.state import MAX_INT32_CN
from .base import BaseConfig


class CNAStateConfig(BaseConfig):
    """Per-bin total CN limit, including both haplotypes."""

    max_cna_value: int = Field(default=10, strict=True, ge=2, le=MAX_INT32_CN)
