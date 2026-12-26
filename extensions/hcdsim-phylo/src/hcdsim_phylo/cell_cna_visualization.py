"""Plot observed-cell CNA heatmaps from the persisted simulate outputs."""

import csv
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap
from unicodedata import east_asian_width

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .cell_cna_input import _load_plot_data, _PlotData
from .config.visualization import CellCNAPlotConfig, CellOrder, PlotFormat
from .tree.full_tree_visualization import _clone_colors_for_ids
from .tree.visualization import _fallback_font_families, _pdf_label, _style_literal_text

_TOTAL_COLORS = (
    "#244B87", "#83A9CF", "#F5F4EF", "#EDB7A9", "#DB8077", "#C75353",
    "#A93842", "#852B36", "#67222E", "#501923", "#38121A",
)
_HAPLOTYPE_COLORS = (
    "#315B9B", "#F5F4EF", "#EDB7A9", "#DB8077", "#C75353", "#A93842",
    "#852B36", "#67222E", "#501923", "#43141E", "#38121A",
)
_HIGH_CN = "#1C0710"
_INK = "#172334"
_AXIS_COLOR = "#536173"
_DIVIDER = "#273547"
_MAX_RENDER_PIXELS = 180_000_000
_MAX_RENDER_SIDE = 36_000


@dataclass(frozen=True, slots=True)
class CellCNAPlotResult:
    """Paths and selection of a successful observed-cell heatmap run."""

    total_heatmap: Path | None
    haplotype_heatmap: Path | None
    order_file: Path
    n_cells: int
    n_bins: int
    chromosomes: tuple[str, ...]
    cell_order: CellOrder
    format: PlotFormat


@dataclass(frozen=True, slots=True)
class _Layout:
    width: float
    height: float
    left: float
    heat_width: float
    panel_height: float
    gap: float
    bottom: float
    rotated: bool
    key: tuple[tuple[tuple[str, ...], ...], ...]
    key_width: float
    key_height: float


def _spectrum(haplotype: bool, max_cn: int):
    colors = _HAPLOTYPE_COLORS if haplotype else _TOTAL_COLORS
    ticks = [str(value) for value in range(11)]
    if max_cn > 10:
        colors = (*colors, _HIGH_CN)
        ticks.append("11" if max_cn == 11 else "≥11")
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors), clip=True)
    return cmap, norm, ticks


def _text_width(text: str) -> int:
    return sum(2 if east_asian_width(char) in {"W", "F"} else 1 for char in text)


def _check_canvas(width: float, height: float, dpi: int) -> None:
    if (
        dpi > _MAX_RENDER_SIDE
        or max(width, height) > _MAX_RENDER_SIDE / dpi
        or width * height > _MAX_RENDER_PIXELS / dpi**2
    ):
        raise ValueError("Figure exceeds the rendering size limit; reduce figure dimensions or DPI")


def _layout(data: _PlotData, config: CellCNAPlotConfig, panels: int, colors: dict[int, str]) -> _Layout:
    width = config.fig_width
    n_cells = len(data.cells)
    desired = min(12.0, max(4.0, 2 + 0.008 * n_cells))
    inline_labels = [f"{_pdf_label(group.name)}  (n={group.stop - group.start})" for group in data.clones]
    inline_width = max(1.35, 0.10 * max(map(_text_width, inline_labels)) + 0.20)
    repeated = len(set(colors.values())) < len(colors)
    key_needed = repeated or inline_width > min(3.1, width * 0.27)
    panel_estimate = desired if config.fig_height is None else (config.fig_height - 2.35) / panels
    key_needed |= any((group.stop - group.start) * panel_estimate / n_cells < 0.24 for group in data.clones)
    key_rows = ()
    key_width = key_height = 0.0
    if key_needed:
        columns = min(3, max(1, int((width - 1.0) / 4.8)))
        key_width = (width - 1.0) / columns
        char_limit = max(8, int((key_width - 0.35) / 0.105))
        entries = []
        for group in data.clones:
            label = (f"{_pdf_label(group.name)} (ID {group.id}, n={group.stop - group.start}, "
                     f"rows {group.start + 1}–{group.stop})")
            entries.append(tuple(wrap(label, width=char_limit, break_on_hyphens=False)))
        key_rows = tuple(tuple(entries[i : i + columns]) for i in range(0, len(entries), columns))
        key_height = 0.46 + sum(0.13 + 0.16 * max(map(len, row)) for row in key_rows)
        inline_width = 0.0

    left = 0.73 + inline_width
    heat_width = width - left - 0.55
    if heat_width < 2.4:
        raise ValueError("Figure width leaves too little room for the heatmap and labels; increase --fig-width")
    n_bins = data.selected_bins
    chrom_widths = [_text_width(span.name) for span in data.chromosomes]
    rotated = any(length * 0.09 > heat_width * (span.stop - span.start) / n_bins
                  for span, length in zip(data.chromosomes, chrom_widths))
    band_height = 0.34 + (0.085 * max(chrom_widths) if rotated else 0)
    header = band_height + (0.32 if panels > 1 else 0.03)
    gap = header + 0.25
    bottom = key_height + 1.12
    reserved = bottom + (panels - 1) * gap + 0.92 + header
    height = reserved + panels * desired if config.fig_height is None else config.fig_height
    panel_height = (height - reserved) / panels
    if panel_height < 1.15:
        raise ValueError("Figure height leaves too little room for heatmaps and annotations; increase --fig-height")
    _check_canvas(width, height, config.dpi)
    return _Layout(width, height, left, heat_width, panel_height, gap, bottom, rotated,
                   key_rows, key_width, key_height)


def _axes(figure: Figure, layout: _Layout, x: float, y: float, width: float, height: float):
    return figure.add_axes((x / layout.width, y / layout.height, width / layout.width, height / layout.height))


def _draw_panel(
    figure, layout, data, matrix, panel_title, bottom, colors, spectrum, fonts,
):
    width, height = layout.width, layout.height
    n_cells, n_bins = matrix.shape
    top = bottom + layout.panel_height
    ax = _axes(figure, layout, layout.left, bottom, layout.heat_width, layout.panel_height)
    extent = (-0.5, n_bins - 0.5, n_cells - 0.5, -0.5)
    cmap, norm, _ = spectrum
    ax.imshow(matrix, cmap=cmap, norm=norm, extent=extent, origin="upper", aspect="auto",
              interpolation="nearest", interpolation_stage="data", rasterized=True)
    boundaries_y = [group.stop - 0.5 for group in data.clones[:-1]]
    boundaries_x = [chrom.stop - 0.5 for chrom in data.chromosomes[:-1]]
    ax.hlines(boundaries_y, extent[0], extent[1], color=_DIVIDER, linewidth=0.55, alpha=0.78)
    ax.vlines(boundaries_x, extent[3], extent[2], color=_DIVIDER, linewidth=0.42, alpha=0.62)
    ax.set(xlim=extent[:2], ylim=extent[2:], xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color(_AXIS_COLOR)
        spine.set_linewidth(0.5)

    strip = _axes(figure, layout, layout.left - 0.25, bottom, 0.14, layout.panel_height)
    strip.set(xlim=(0, 1), ylim=extent[2:])
    strip.set_axis_off()
    for group in data.clones:
        strip.add_patch(Rectangle((0, group.start - 0.5), 1, group.stop - group.start, color=colors[group.id], lw=0))
        if not layout.key:
            text = strip.text(-0.60, (group.start + group.stop - 1) / 2,
                              f"{_pdf_label(group.name)}  (n={group.stop - group.start})",
                              transform=strip.get_yaxis_transform(), ha="right", va="center",
                              fontsize=9, color=_INK)
            _style_literal_text(text, fonts)
    strip.hlines(boundaries_y, 0, 1, color="white", linewidth=0.7)

    band = _axes(figure, layout, layout.left, top + 0.06, layout.heat_width, 0.23)
    band.set(xlim=extent[:2], ylim=(0, 1))
    band.set_axis_off()
    for index, span in enumerate(data.chromosomes):
        band.add_patch(Rectangle((span.start - 0.5, 0), span.stop - span.start, 1,
                                 color=("#E6EDF2", "#F3F6F8")[index % 2], lw=0))
        text = band.text((span.start + span.stop - 1) / 2, 1.08 if layout.rotated else 0.50,
                         _pdf_label(span.name), fontsize=8.0 if layout.rotated else 9,
                         rotation=60 if layout.rotated else 0, ha="center",
                         va="bottom" if layout.rotated else "center", color=_INK)
        _style_literal_text(text, fonts)
    if panel_title:
        label_y = top + 0.40
        if layout.rotated:
            label_y += 0.085 * max(_text_width(span.name) for span in data.chromosomes)
        figure.text(layout.left / width, label_y / height, panel_title, color=_INK, weight="bold", fontsize=12)


def _draw_key(figure, layout, data, colors, fonts):
    if not layout.key:
        return
    width, height = layout.width, layout.height
    repeated = len(set(colors.values())) < len(colors)
    title = "True clone key · 1-based heatmap rows"
    if repeated:
        title += " · some colors repeat"
    figure.text(0.5 / width, layout.key_height / height, title, fontsize=10,
                color=_INK, weight="bold", va="top")
    y = layout.key_height - 0.32
    groups = iter(data.clones)
    for row in layout.key:
        for col, lines in enumerate(row):
            group = next(groups)
            x = 0.5 + col * layout.key_width
            figure.add_artist(Rectangle((x / width, (y - 0.10) / height), 0.10 / width, 0.10 / height,
                                        transform=figure.transFigure, color=colors[group.id], lw=0))
            text = figure.text((x + 0.19) / width, y / height, "\n".join(lines), fontsize=8.5,
                               color=_INK, va="top", linespacing=1.2)
            _style_literal_text(text, fonts)
        y -= 0.13 + 0.16 * max(map(len, row))


def _draw_footer(figure, layout, data, spectrum, haplotype):
    width, height = layout.width, layout.height
    figure.text((layout.left + layout.heat_width / 2) / width, (layout.bottom - 0.21) / height,
                "Genomic bin order", fontsize=9, ha="center", va="top", color=_AXIS_COLOR)
    cmap, norm, ticks = spectrum
    bar_width = min(5.6, layout.heat_width)
    cax = _axes(figure, layout, layout.left, layout.key_height + 0.53, bar_width, 0.17)
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                          ticks=list(range(len(ticks))), spacing="uniform")
    bar.set_ticklabels(ticks)
    bar.ax.tick_params(labelsize=8, length=2.0, pad=2, color=_AXIS_COLOR, labelcolor=_INK)
    bar.outline.set_linewidth(0.45)
    neutral = 1 if haplotype else 2
    figure.text(layout.left / width, (layout.key_height + 0.10) / height,
                f"Absolute CN   ·   Neutral {neutral}   ·   Configured upper limit {data.max_cn}",
                fontsize=8, color=_AXIS_COLOR, va="bottom")


def _save_heatmap(path, data, config, matrices, colors, layout, *, haplotype):
    spectrum = _spectrum(haplotype, data.max_cn)
    fonts = _fallback_font_families(
        [*(_pdf_label(group.name) for group in data.clones), *(span.name for span in data.chromosomes)]
    )
    figure = Figure(figsize=(layout.width, layout.height), dpi=config.dpi, facecolor="white")
    FigureCanvasAgg(figure)
    try:
        title = "Haplotype-specific copy number" if haplotype else "Total copy number"
        figure.text(0.48 / layout.width, 1 - 0.27 / layout.height, title, va="top",
                    color=_INK, fontsize=18, weight="bold")
        selection = f"{len(data.chromosomes)} chromosomes" if len(data.chromosomes) != 1 else "1 chromosome"
        row_order = "local-tree DFS" if config.cell_order == "tree" else "matrix order"
        figure.text(0.48 / layout.width, 1 - 0.65 / layout.height,
                    f"Observed cells · {len(data.cells):,} cells · {data.selected_bins:,} bins · {selection}"
                    f"  /  True clone groups · {row_order} within clones",
                    va="top", color=_AXIS_COLOR, fontsize=9)
        titles = ("Maternal CN", "Paternal CN") if haplotype else ("",)
        for index, (matrix, panel_title) in enumerate(zip(matrices, titles, strict=True)):
            bottom = layout.bottom + (len(matrices) - index - 1) * (layout.panel_height + layout.gap)
            _draw_panel(figure, layout, data, matrix, panel_title, bottom, colors, spectrum, fonts)
        _draw_footer(figure, layout, data, spectrum, haplotype)
        _draw_key(figure, layout, data, colors, fonts)
        with path.open("xb") as handle:
            figure.savefig(handle, format=config.format, dpi=config.dpi, facecolor="white")
    except (OSError, ValueError, RuntimeError) as exc:
        raise type(exc)(f"{path}: {exc}") from exc
    finally:
        figure.clear()


def _output_paths(root: Path, config: CellCNAPlotConfig):
    outdir = (config.outdir if config.outdir is not None else root / "visualization").resolve()
    reserved = ((root / name).resolve() for name in ("tree", "genome", "profile", "truth", "logs"))
    if outdir == root or any(outdir.is_relative_to(path) for path in reserved):
        raise ValueError(f"{outdir}: write plots outside the scientific input directories")
    if outdir.exists() and not outdir.is_dir():
        raise NotADirectoryError(f"{outdir}: expected an output directory")
    total = outdir / f"cell_total_cn_heatmap.{config.format}" if config.mode != "haplotype" else None
    haplotype = outdir / f"cell_haplotype_cn_heatmap.{config.format}" if config.mode != "total" else None
    order = outdir / "cell_heatmap_order.csv"
    for destination in (total, haplotype, order):
        if destination is not None and (destination.exists() or destination.is_symlink()):
            raise FileExistsError(f"{destination}: output already exists")
    return outdir, total, haplotype, order


def plot_cell_cna(config: CellCNAPlotConfig) -> CellCNAPlotResult:
    """Plot persisted CNA profiles with true clone groups and exclusive outputs."""
    config = CellCNAPlotConfig.model_validate(config.model_dump(mode="python"))
    root = config.input_dir.resolve()
    outdir, total_path, haplotype_path, order_file = _output_paths(root, config)
    _check_canvas(config.fig_width, config.fig_height or 1.0, config.dpi)
    data = _load_plot_data(root, config)
    colors = _clone_colors_for_ids([clone.id for clone in data.clones], data.clones[0].id)
    total_layout = _layout(data, config, 1, colors) if total_path is not None else None
    haplotype_layout = _layout(data, config, 2, colors) if haplotype_path is not None else None
    outdir.mkdir(parents=True, exist_ok=True)

    if total_path is not None:
        total = data.total if data.total is not None else data.maternal + data.paternal
        _save_heatmap(total_path, data, config, (total,), colors, total_layout, haplotype=False)
        del total
    if haplotype_path is not None:
        _save_heatmap(haplotype_path, data, config, (data.maternal, data.paternal), colors,
                      haplotype_layout, haplotype=True)
    with order_file.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(("row_index", "cell_name", "node_id", "clone_id", "clone_name"))
        writer.writerows((i, cell.name, cell.id, cell.clone_id, cell.clone_name) for i, cell in enumerate(data.cells))
    return CellCNAPlotResult(
        total_path, haplotype_path, order_file, len(data.cells), data.selected_bins,
        tuple(span.name for span in data.chromosomes), config.cell_order, config.format,
    )
