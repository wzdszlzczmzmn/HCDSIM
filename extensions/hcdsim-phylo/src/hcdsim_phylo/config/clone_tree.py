from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from math import isfinite
from numbers import Real

from pydantic import Field, FilePath, ValidationError, field_validator, model_validator

from .base import BaseConfig


def _checked_proportion_fractions(proportions: object) -> dict[str, Fraction]:
    if not isinstance(proportions, dict) or not proportions:
        raise ValueError("clone_proportions must be a nonempty dictionary")
    values = {}
    for name, value in proportions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("clone_proportions keys must be nonblank strings")
        message = f"clone_proportions[{name!r}] must be a finite positive number"
        if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
            # Pydantic reports ValueError as a field validation error.
            raise ValueError(message)  # noqa: TRY004
        try:
            number = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(message) from exc
        if not isfinite(number) or number <= 0:
            raise ValueError(message)
        values[name] = Fraction(str(number))
    if abs(sum(values.values()) - 1) > Fraction(1, 10**9):
        raise ValueError("clone_proportions must sum to 1 within an absolute tolerance of 1e-9")
    return values


def _check_proportion_names(provided: set[str], expected: set[str]) -> None:
    if provided != expected:
        raise ValueError(
            "clone_proportions names must match all clone nodes. "
            f"Missing: {sorted(expected - provided)!r}. Extra: {sorted(provided - expected)!r}."
        )


class CloneTreeConfig(BaseConfig):
    """Inputs for clone tree construction and allocation of cells to its nodes."""

    clone_no: int = Field(
        default=2, strict=True, ge=2, description="Exact random-tree node count, including normal"
    )
    cell_no: int = Field(default=2, strict=True, ge=1, description="Observed cells, including normal")
    tree_alpha: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    tree_beta: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    max_tree_depth: int = Field(default=4, strict=True, ge=1)
    tree_depth_sigma: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    max_node_children: int = Field(default=4, strict=True, ge=2)
    tree_balance_factor: float = Field(
        default=0.8, ge=0, le=1, allow_inf_nan=False,
        description="Threshold factor for read-only random-tree evaluation (0 disables it)",
    )
    clone_proportions: dict[str, float] | None = Field(
        default=None, description="Target proportions for all clone names, including normal"
    )
    tree_newick: FilePath | None = Field(default=None)

    @field_validator(
        "tree_alpha", "tree_beta", "tree_depth_sigma", "tree_balance_factor",
        mode="before",
    )
    @classmethod
    def _validate_float_input(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str, bytes)):
            # Pydantic turns ValueError into a field-level ValidationError.
            raise ValueError("expected a real number or numeric text")  # noqa: TRY004
        return value

    @field_validator("clone_proportions", mode="before")
    @classmethod
    def _validate_clone_proportions(cls, value: object) -> object:
        if value is not None:
            _checked_proportion_fractions(value)
        return value

    @model_validator(mode="after")
    def _validate_random_tree_allocation(self) -> "CloneTreeConfig":
        if self.tree_newick is not None:
            return self
        if self.cell_no < self.clone_no:
            raise ValueError("cell_no must be at least clone_no for a random tree")
        if self.clone_proportions is not None:
            names = {"normal", *(f"clone{i}" for i in range(1, self.clone_no))}
            _check_proportion_names(set(self.clone_proportions), names)
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _keep_previous_values_on_error(
        cls,
        values: object,
        handler: Callable[[object], "CloneTreeConfig"],
    ) -> "CloneTreeConfig":
        if not isinstance(values, cls):
            return handler(values)

        # Pydantic applies assignments before running after-model validators.
        previous_values = vars(values).copy()
        previous_fields = values.model_fields_set.copy()
        try:
            return handler(values)
        except ValidationError:
            current_values = vars(values)
            current_values.clear()
            current_values.update(previous_values)
            values.model_fields_set.intersection_update(previous_fields)
            raise
