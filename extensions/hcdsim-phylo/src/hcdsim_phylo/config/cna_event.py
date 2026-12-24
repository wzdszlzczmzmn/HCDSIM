"""Event parameters adapted from HCDSIM 2.0.5, main.py lines 72–93 and 526–555."""

from decimal import Decimal
from math import fsum, isclose, sqrt
from numbers import Real
from sys import float_info
from typing import Annotated

from pydantic import BeforeValidator, Field, model_validator

from .base import BaseConfig

# Generator.poisson reserves ten standard deviations below the int64 limit.
_INT64_MAX = 2**63 - 1
_MAX_POISSON_MEAN = int(_INT64_MAX - 10 * sqrt(_INT64_MAX))
_WEIGHT_TOLERANCE = sqrt(float_info.epsilon)


def _require_real(value: object) -> object:
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise ValueError("expected a real number")  # noqa: TRY004 (Pydantic field validation)
    return value


_Probability = Annotated[
    float, Field(ge=0, le=1, allow_inf_nan=False), BeforeValidator(_require_real),
]
_Weight = Annotated[float, Field(ge=0, allow_inf_nan=False), BeforeValidator(_require_real)]
_Lambda = Annotated[int, Field(strict=True, ge=0, le=_MAX_POISSON_MEAN)]


class _EventSamplingConfig(BaseConfig):
    """Shared parameters and validation for the original sampling distributions."""

    cna_prob: _Probability = 0.02
    del_prob: _Probability = 0.2
    cna_copy_param: _Probability = Field(default=0.5, gt=0)
    weights: list[_Weight] = Field(default_factory=lambda: [0.3, 0.4, 0.2, 0.1], min_length=1)
    lambdas: list[_Lambda] = Field(default_factory=lambda: [5, 20, 100, 300], min_length=1)

    @model_validator(mode="after")
    def _validate_mixture(self) -> "_EventSamplingConfig":
        if len(self.weights) != len(self.lambdas):
            raise ValueError("weights and lambdas must have the same length")
        if (any(weight > 1.0 + _WEIGHT_TOLERANCE for weight in self.weights)
                or not isclose(fsum(self.weights), 1.0, rel_tol=0.0, abs_tol=_WEIGHT_TOLERANCE)):
            raise ValueError("weights must sum to 1")
        return self


class CellCNAEventConfig(_EventSamplingConfig):
    """Only the five sampling parameters active on a tumor cell lineage edge."""


class CNAEventConfig(_EventSamplingConfig):
    """Original HCDSIM event settings shared by the local event mechanisms."""

    chrom_cna_no: int = Field(default=2, strict=True, ge=0)
    chrom_arm_rate: _Probability = 0.75
    loh_cna_no: int = Field(default=15, strict=True, ge=0)
    wgd: bool = Field(default=False, strict=True)
    max_ploidy: int | None = Field(default=None, strict=True, gt=0)

    @model_validator(mode="after")
    def _validate_ploidy(self) -> "CNAEventConfig":
        if self.wgd and self.max_ploidy is not None and self.max_ploidy < 4:
            raise ValueError("initial WGD requires max_ploidy >= 4")
        return self
