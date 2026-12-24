"""Configuration for a single reference FASTA and its haplotypes."""

from decimal import Decimal
from numbers import Real
from typing import Annotated, Literal

from pydantic import Field, FilePath, StrictStr, field_validator, model_validator

from ..genome.layout import CENTROMERES
from .base import BaseConfig


class GenomeConfig(BaseConfig):
    """Settings for selected chromosomes, fixed bins and candidate SNPs."""

    ref_genome: FilePath
    chromosomes: list[StrictStr] = Field(default_factory=lambda: [f"chr{i}" for i in range(1, 23)], min_length=1)
    genome_version: Literal["hg19", "hg38", "custom"] = "hg38"
    centromeres: dict[StrictStr, Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=dict)
    bin_size: int = Field(default=100_000, strict=True, ge=1)
    snp_list: FilePath | None = None
    snp_ratio: float = Field(default=0.001, ge=0, le=1, allow_inf_nan=False)
    heho_ratio: float = Field(default=0.67, ge=0, le=1, allow_inf_nan=False)

    @field_validator("genome_version", mode="before")
    @classmethod
    def _normalize_genome_version(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator("snp_ratio", "heho_ratio", mode="before")
    @classmethod
    def _validate_ratio_type(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
            raise ValueError("expected a real number")  # noqa: TRY004 (Pydantic field validation)
        return value

    @model_validator(mode="after")
    def _validate_chromosomes(self) -> "GenomeConfig":
        names = set(self.chromosomes)
        if any(not name or any(char.isspace() or char == "\0" for char in name) for name in names):
            raise ValueError("chromosome names must be non-empty and contain no whitespace or null characters")
        if len(names) != len(self.chromosomes):
            raise ValueError("chromosomes must not contain duplicate names")

        extra = self.centromeres.keys() - names
        if extra:
            raise ValueError(f"Centromeres supplied for non-selected chromosomes: {sorted(extra)!r}")
        builtins = CENTROMERES.get(self.genome_version, {})
        missing = names - self.centromeres.keys() - builtins.keys()
        if missing:
            raise ValueError(f"Explicit centromere required for chromosomes: {sorted(missing)!r}")
        return self
