"""Read and validate the persisted truth needed by observed-cell CNA plots."""

import csv
import json
import logging
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path

import numpy as np

from .config.visualization import CellCNAPlotConfig
from .genome.state import MAX_INT32_CN
from .tree.clone_tree import iter_nodes
from .tree.io import _prepare_newick, load_tree_from_newick

logger = logging.getLogger(__name__)

_CLONE_HEADER = ("node", "parent", "depth", "cell_no", "edge_length")
_OBSERVED_HEADER = ("cell_id", "cell_name", "clone_id", "clone_name")
_NODE_HEADER = (
    "node_id", "node_name", "parent_id", "node_type", "clone_id", "clone_name",
    "depth", "cell_no", "interval_start", "interval_end", "edge_length",
)
_BIN_HEADER = ("bin_id", "chromosome", "start", "end", "arm", "reference_heterozygous")
_COORDINATE_COLUMNS = ("Chromosome", "Start", "End")
_ROLES = {"clone_founder", "cell_ancestor", "observed_cell"}


@dataclass(frozen=True, slots=True)
class _Clone:
    name: str
    parent: str
    count: int


@dataclass(frozen=True, slots=True)
class _Cell:
    id: int
    name: str
    clone_id: int
    clone_name: str


@dataclass(frozen=True, slots=True)
class _TreeRow:
    id: int
    parent_id: int | None
    role: str
    clone_id: int
    clone_name: str
    depth: int


@dataclass(frozen=True, slots=True)
class _CloneSpan:
    id: int
    name: str
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class _ChromosomeSpan:
    name: str
    start: int
    stop: int


@dataclass(slots=True)
class _PlotData:
    cells: tuple[_Cell, ...]
    clones: tuple[_CloneSpan, ...]
    chromosomes: tuple[_ChromosomeSpan, ...]
    total_bins: int
    max_cn: int
    maternal: np.ndarray | None
    paternal: np.ndarray | None
    total: np.ndarray | None

    @property
    def selected_bins(self) -> int:
        return self.chromosomes[-1].stop


@contextmanager
def _csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            yield reader
        except (csv.Error, UnicodeError) as exc:
            raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc


def _table(path: Path, header: tuple[str, ...]):
    with _csv_rows(path) as reader:
        if tuple(next(reader, ())) != header:
            raise ValueError(f"{path}: expected CSV header {', '.join(header)}")
        for row in reader:
            location = f"{path}, line {reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location}: expected {len(header)} fields, got {len(row)}")
            yield location, row


def _decimal(text: str, field: str, location: str) -> int:
    if not text.isascii() or not text.isdecimal():
        raise ValueError(f"{location}: {field} must be a non-negative integer, got {text!r}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{location}: {field} is too large") from exc


def _read_max_cn(path: Path) -> int:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))["cna_state"]["max_cna_value"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: expected cna_state.max_cna_value") from exc
    if type(value) is not int or not 2 <= value <= MAX_INT32_CN:
        raise ValueError(f"{path}: cna_state.max_cna_value must be an integer from 2 to {MAX_INT32_CN}")
    return value


def _read_clones(path: Path) -> dict[str, _Clone]:
    clones = {}
    depths = {}
    children = defaultdict(list)
    for location, (name, parent, depth, count, length) in _table(path, _CLONE_HEADER):
        if not name or name in clones or "\0" in name:
            raise ValueError(f"{location}: empty, invalid or duplicate clone name {name!r}")
        if not clones:
            if name != "normal" or parent:
                raise ValueError(f"{location}: clone tree must start at the normal root")
        elif parent not in clones:
            raise ValueError(f"{location}: clone {name!r} does not have an earlier parent {parent!r}")
        expected_depth = depths[parent] + 1 if parent else 0
        if _decimal(depth, "depth", location) != expected_depth or length:
            raise ValueError(f"{location}: inconsistent clone depth or unexpected branch length")
        size = _decimal(count, "cell_no", location)
        if not size:
            raise ValueError(f"{location}: clone {name!r} has no observed cells")
        clones[name] = _Clone(name, parent, size)
        depths[name] = expected_depth
        children[parent].append(name)
    if not clones:
        raise ValueError(f"{path}: no clone rows")
    pending = deque(["normal"])
    for name in clones:
        if pending.popleft() != name:
            raise ValueError(f"{path}: clone rows must be in breadth-first order at {name!r}")
        pending.extend(children[name])
    return clones


def _read_observed(path: Path, clones: dict[str, _Clone]) -> tuple[dict[str, _Cell], dict[str, int]]:
    cells = {}
    cell_ids = set()
    clone_ids = {}
    names_by_id = {}
    for location, (cell_id, name, clone_id, clone_name) in _table(path, _OBSERVED_HEADER):
        node_id = _decimal(cell_id, "cell_id", location)
        owner = _decimal(clone_id, "clone_id", location)
        if not name or "\0" in name or name in cells or node_id in cell_ids:
            raise ValueError(f"{location}: empty, invalid or duplicate observed-cell name or ID {name!r}")
        if name in clones or clone_name not in clones:
            raise ValueError(f"{location}: invalid cell name or unknown clone {clone_name!r} for {name!r}")
        if clone_ids.setdefault(clone_name, owner) != owner or names_by_id.setdefault(owner, clone_name) != clone_name:
            raise ValueError(f"{location}: inconsistent clone ID/name for {clone_name!r}")
        cells[name] = _Cell(node_id, name, owner, clone_name)
        cell_ids.add(node_id)
    counts = Counter(cell.clone_name for cell in cells.values())
    for name, clone in clones.items():
        if counts[name] != clone.count:
            raise ValueError(f"{path}: clone {name!r} has {counts[name]} cells, expected {clone.count}")
    if cell_ids.intersection(names_by_id):
        raise ValueError(f"{path}: observed-cell IDs overlap founder IDs")
    return cells, clone_ids


def _read_full_nodes(path: Path, clones: dict[str, _Clone], clone_ids: dict[str, int]) -> dict[str, _TreeRow]:
    nodes = {}
    ids = set()
    for location, row in _table(path, _NODE_HEADER):
        identifier, name, parent, role, owner, clone, depth, count, start, end, length = row
        identifier = _decimal(identifier, "node_id", location)
        parent = _decimal(parent, "parent_id", location) if parent else None
        owner = _decimal(owner, "clone_id", location)
        depth = _decimal(depth, "depth", location)
        count = _decimal(count, "cell_no", location)
        if not name or "\0" in name or name in nodes or identifier in ids:
            raise ValueError(f"{location}: empty, invalid or duplicate node ID or name {name!r}")
        if role not in _ROLES or clone_ids.get(clone) != owner:
            raise ValueError(f"{location}: invalid role or clone assignment for {name!r}")
        if role == "clone_founder":
            if name != clone or identifier != owner or count != clones[clone].count:
                raise ValueError(f"{location}: inconsistent founder ID, name or quota for {name!r}")
        elif name in clones or count:
            raise ValueError(f"{location}: inconsistent local node identity or quota for {name!r}")
        try:
            valid_interval = 0 <= float(start) <= float(end) <= 1
        except ValueError:
            valid_interval = False
        if length or not valid_interval:
            raise ValueError(f"{location}: invalid interval or unexpected branch length for {name!r}")
        nodes[name] = _TreeRow(identifier, parent, role, owner, clone, depth)
        ids.add(identifier)
    return nodes


def _read_topology(path: Path):
    # Text mode without newline="" would change embedded CRLF within quoted names.
    try:
        text = path.read_bytes().decode("utf-8")
        root = load_tree_from_newick(text)
        _, explicit_names = _prepare_newick(text)
        ordered = list(iter_nodes(root))
        if len(explicit_names) != len(ordered) or any(node.edge_length is not None for node in ordered):
            raise ValueError("every node must have an explicit name and no numeric branch length")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}; use --cell-order matrix to plot without a tree") from exc
    return ordered


def _tree_cell_order(
    root: Path, clones: dict[str, _Clone], cells: dict[str, _Cell], clone_ids: dict[str, int],
) -> list[_Cell]:
    table = root / "tree/full_tree_nodes.csv"
    newick = root / "tree/full_tree.newick"
    nodes = _read_full_nodes(table, clones, clone_ids)
    ordered = _read_topology(newick)
    if {node.name for node in ordered} != nodes.keys():
        raise ValueError(f"{newick}: node names do not match {table.name}")
    founders = [node.name for node in ordered if nodes[node.name].role == "clone_founder"]
    if founders != list(clones):
        raise ValueError(f"{newick}: founder names or order do not match clone_nodes.csv")

    local_roots = {}
    observed_names = set()
    for node in ordered:
        record = nodes[node.name]
        parent = nodes[node.parent.name] if node.parent is not None else None
        if record.parent_id != (parent.id if parent else None) or record.depth != node.depth:
            raise ValueError(f"{table}: parent ID or depth of {node.name!r} disagrees with {newick.name}")
        if record.role == "clone_founder":
            parent_name = node.parent.name if node.parent is not None else ""
            if parent_name != clones[node.name].parent or (parent and parent.role != "clone_founder"):
                raise ValueError(f"{newick}: founder {node.name!r} disagrees with clone skeleton")
            local = [child for child in node.children if nodes[child.name].role != "clone_founder"]
            if len(local) != 1:
                raise ValueError(f"{newick}: founder {node.name!r} needs exactly one local tree root")
            local_roots[node.name] = local[0]
        else:
            if parent is None or parent.clone_id != record.clone_id:
                raise ValueError(f"{newick}: local node {node.name!r} crosses a clone boundary")
            if record.role == "cell_ancestor":
                if len(node.children) < 2:
                    raise ValueError(f"{newick}: local ancestor {node.name!r} needs at least two children")
            else:
                identity = _Cell(record.id, node.name, record.clone_id, record.clone_name)
                if node.children or cells.get(node.name) != identity:
                    raise ValueError(f"{table}: observed cell {node.name!r} disagrees with tree or observed_cells.csv")
                observed_names.add(node.name)
    if observed_names != cells.keys():
        raise ValueError(f"{table}: missing cells from observed_cells.csv")

    cell_order = []
    for name in clones:
        stack = [local_roots[name]]
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(reversed(node.children))
            else:
                cell_order.append(cells[node.name])
    if len(cell_order) != len(cells) or len({cell.id for cell in cell_order}) != len(cells):
        raise ValueError(f"{newick}: local DFS did not visit each observed cell exactly once")
    return cell_order


def _read_bins(path: Path) -> list[tuple[str, int, int]]:
    bins = []
    seen = set()
    previous = None
    previous_end = 0
    for location, (bin_id, name, start, end, arm, heterozygous) in _table(path, _BIN_HEADER):
        if _decimal(bin_id, "bin_id", location) != len(bins):
            raise ValueError(f"{location}: bin_id must equal {len(bins)}")
        if not name or any(char.isspace() or char == "\0" for char in name):
            raise ValueError(f"{location}: invalid chromosome name {name!r}")
        if name != previous:
            if name in seen:
                raise ValueError(f"{location}: chromosome {name!r} appears in multiple blocks")
            seen.add(name)
            previous, previous_end = name, 0
        start = _decimal(start, "start", location)
        end = _decimal(end, "end", location)
        if start != previous_end + 1 or end < start or arm not in {"p", "q"} or heterozygous not in {"0", "1"}:
            raise ValueError(f"{location}: invalid or non-contiguous bin {name}:{start}-{end}")
        bins.append((name, start, end))
        previous_end = end
    if not bins:
        raise ValueError(f"{path}: no bins")
    width = max(end - start + 1 for _, start, end in bins)
    for index, ((name, start, end), (following, _, _)) in enumerate(pairwise(bins)):
        if following == name and end - start + 1 != width:
            raise ValueError(f"{path}: bin {index} is short before the end of chromosome {name!r}")
    return bins


def _select_bins(bins, requested, path):
    available = {name for name, _, _ in bins}
    selected = available if requested is None else set(requested)
    if missing := selected - available:
        raise ValueError(f"{path}: unknown chromosomes {sorted(missing)!r}")
    spans = []
    columns = []
    for name, group in groupby(enumerate(bins), key=lambda row: row[1][0]):
        if name in selected:
            start = len(columns)
            columns.extend(index for index, _ in group)
            spans.append(_ChromosomeSpan(name, start, len(columns)))
    return tuple(spans), {original: target for target, original in enumerate(columns)}


@lru_cache(maxsize=1024)
def _state(value: str, max_cn: int) -> tuple[int, int]:
    first, _, second = value.partition("|")
    if not (first.isascii() and first.isdecimal() and second.isascii() and second.isdecimal()):
        raise ValueError(f"invalid HSCN {value!r}; expected non-negative integers m|p")
    maternal, paternal = int(first), int(second)
    if maternal + paternal > max_cn:
        raise ValueError(f"HSCN {value!r} exceeds configured total CN limit {max_cn}")
    return maternal, paternal


def _read_matrix_row(row, source_bins, index, n_cells, max_cn, normal_columns, location):
    if index >= len(source_bins):
        raise ValueError(f"{location}: extra matrix row after the final bin")
    chrom, start, end = source_bins[index]
    if len(row) != n_cells + 3 or row[:3] != [chrom, str(start), str(end)]:
        raise ValueError(f"{location}: coordinate or column count disagrees with bin {index} ({chrom}:{start}-{end})")
    try:
        states = [_state(value, max_cn) for value in row[3:]]
    except ValueError as exc:
        raise ValueError(f"{location}, {chrom}:{start}-{end}: {exc}") from exc
    if any(states[column] != (1, 1) for column in normal_columns):
        raise ValueError(f"{location}, {chrom}:{start}-{end}: normal cells must have HSCN 1|1")
    return states


def _read_matrix(path, bins, columns, cells, clones, tree_order, max_cn, mode):
    with _csv_rows(path) as reader:
        header = next(reader, ())
        names = header[3:]
        if tuple(header[:3]) != _COORDINATE_COLUMNS or len(set(header)) != len(header):
            raise ValueError(f"{path}: invalid coordinate fields or duplicate HSCN column names")
        if set(names) != cells.keys():
            missing, extra = cells.keys() - set(names), set(names) - cells.keys()
            raise ValueError(f"{path}: HSCN columns disagree with observed_cells.csv; "
                             f"missing={sorted(missing)!r}, extra={sorted(extra)!r}")
        if list(names) != list(cells):
            logger.warning("%s: HSCN column order differs from observed_cells.csv; matching by name", path)
        by_clone = defaultdict(list)
        for name in names:
            by_clone[cells[name].clone_name].append(cells[name])
        order = tuple(tree_order) if tree_order is not None else tuple(
            cell for clone in clones for cell in by_clone[clone]
        )
        source = {name: index for index, name in enumerate(names)}
        permutation = [source[cell.name] for cell in order]
        normal_columns = [source[cell.name] for cell in by_clone["normal"]]
        shape = (len(names), len(columns))
        dtype = np.uint8 if max_cn <= 255 else np.uint16 if max_cn <= 65535 else np.int32
        maternal = np.empty(shape, dtype=dtype, order="F") if mode != "total" else None
        paternal = np.empty_like(maternal) if maternal is not None else None
        total = np.empty(shape, dtype=dtype, order="F") if mode == "total" else None
        count = 0
        for index, row in enumerate(reader):
            location = f"{path}, line {reader.line_num}"
            states = _read_matrix_row(row, bins, index, len(names), max_cn, normal_columns, location)
            count += 1
            target = columns.get(index)
            if target is None:
                continue
            if total is not None:
                total[:, target] = [sum(states[i]) for i in permutation]
            else:
                maternal[:, target] = [states[i][0] for i in permutation]
                paternal[:, target] = [states[i][1] for i in permutation]
        if count != len(bins):
            raise ValueError(f"{path}: expected {len(bins)} matrix rows, got {count}")
    return order, maternal, paternal, total


def _load_plot_data(root: Path, config: CellCNAPlotConfig) -> _PlotData:
    max_cn = _read_max_cn(root / "config.json")
    clones = _read_clones(root / "tree/clone_nodes.csv")
    cells, clone_ids = _read_observed(root / "tree/observed_cells.csv", clones)
    bins_path = root / "genome/bins.csv"
    bins = _read_bins(bins_path)
    spans, columns = _select_bins(bins, config.chromosomes, bins_path)
    if config.cell_order == "tree":
        try:
            tree_order = _tree_cell_order(root, clones, cells, clone_ids)
        except FileNotFoundError as exc:
            raise ValueError(f"{exc}; use --cell-order matrix to plot without a tree") from exc
    else:
        tree_order = None
    order, maternal, paternal, total = _read_matrix(
        root / "profile/cell_cna_profile.csv", bins, columns, cells, clones, tree_order, max_cn, config.mode,
    )
    clone_spans = []
    start = 0
    for clone in clones.values():
        stop = start + clone.count
        clone_spans.append(_CloneSpan(clone_ids[clone.name], clone.name, start, stop))
        start = stop
    return _PlotData(order, tuple(clone_spans), spans, len(bins), max_cn, maternal, paternal, total)
