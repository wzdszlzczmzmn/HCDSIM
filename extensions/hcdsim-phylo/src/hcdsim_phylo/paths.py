import errno
import json
from dataclasses import dataclass
from pathlib import Path

from .config import CellTreeSimulationConfig, SimulationConfig


@dataclass(frozen=True)
class OutputPaths:
    """Absolute paths for the files and directories of a simulation."""

    root: Path
    tree_dir: Path
    logs_dir: Path
    config_file: Path
    log_file: Path

    @property
    def clone_tree_file(self) -> Path:
        return self.tree_dir / "clone_tree.newick"

    @property
    def clone_nodes_file(self) -> Path:
        return self.tree_dir / "clone_nodes.csv"

    @property
    def clone_tree_pdf(self) -> Path:
        return self.tree_dir / "clone_tree.pdf"

    @property
    def full_tree_file(self) -> Path:
        return self.tree_dir / "full_tree.newick"

    @property
    def full_tree_nodes_file(self) -> Path:
        return self.tree_dir / "full_tree_nodes.csv"

    @property
    def observed_cells_file(self) -> Path:
        return self.tree_dir / "observed_cells.csv"

    @property
    def full_tree_pdf(self) -> Path:
        return self.tree_dir / "full_tree.pdf"

    @property
    def metadata_file(self) -> Path:
        return self.root / "metadata.json"


def initialize_output(outdir: Path) -> OutputPaths:
    """Create the output layout in a new or empty directory."""
    root = outdir.resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except FileExistsError as error:
        raise NotADirectoryError(errno.ENOTDIR, "Output path is not a directory", root) from error

    if next(root.iterdir(), None) is not None:
        raise FileExistsError(errno.EEXIST, "Output directory is not empty", root)

    tree_dir = root / "tree"
    logs_dir = root / "logs"
    tree_dir.mkdir()
    logs_dir.mkdir()
    return OutputPaths(
        root=root,
        tree_dir=tree_dir,
        logs_dir=logs_dir,
        config_file=root / "config.json",
        log_file=logs_dir / "simulation.log",
    )


def save_config(config: SimulationConfig | CellTreeSimulationConfig, path: Path) -> None:
    """Write a complete UTF-8 JSON snapshot to a new file."""
    snapshot = config.model_dump(mode="json")
    snapshot["output"]["outdir"] = str(config.output.outdir.resolve())
    if config.clone_tree.tree_newick is not None:
        snapshot["clone_tree"]["tree_newick"] = str(config.clone_tree.tree_newick.resolve())

    contents = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(contents)
