"""Settings for plotting persisted observed-cell CNA profiles."""

from pathlib import Path
from typing import Literal, get_args

from pydantic import Field, StrictStr, field_validator

from .base import BaseConfig

PlotMode = Literal["total", "haplotype", "both"]
CellOrder = Literal["tree", "matrix"]
PlotFormat = Literal["png", "pdf"]
PLOT_MODES = get_args(PlotMode)
CELL_ORDERS = get_args(CellOrder)
PLOT_FORMATS = get_args(PlotFormat)


class CellCNAPlotConfig(BaseConfig):
    """Configure plots from a completed simulate output directory."""

    input_dir: Path
    outdir: Path | None = None
    mode: PlotMode = "both"
    cell_order: CellOrder = "tree"
    chromosomes: list[StrictStr] | None = None
    format: PlotFormat = "png"
    dpi: int = Field(300, strict=True, gt=0)
    fig_width: float = Field(18, strict=True, gt=0, allow_inf_nan=False)
    fig_height: float | None = Field(None, strict=True, gt=0, allow_inf_nan=False)

    @field_validator("chromosomes")
    @classmethod
    def _check_chromosomes(cls, names: list[str] | None) -> list[str] | None:
        if names is not None and (not names or "" in names or len(set(names)) != len(names)):
            raise ValueError("chromosomes must be a non-empty selection of distinct names")
        return names
