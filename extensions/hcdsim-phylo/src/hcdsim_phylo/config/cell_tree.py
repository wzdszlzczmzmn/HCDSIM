from decimal import Decimal
from numbers import Real

from pydantic import Field, field_validator

from .base import BaseConfig


class CellTreeConfig(BaseConfig):
    """Topology parameters for an independent local cell tree."""

    tree_alpha: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    tree_beta: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    max_node_children: int = Field(default=4, strict=True, ge=2)

    @field_validator("tree_alpha", "tree_beta", mode="before")
    @classmethod
    def _validate_float_input(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str, bytes)):
            # Pydantic turns ValueError into a field-level ValidationError.
            raise ValueError("expected a real number or numeric text")  # noqa: TRY004
        return value
