import errno
import json
from dataclasses import dataclass
from pathlib import Path

from .config import (
    CellTreeSimulationConfig,
    CloneCNASimulationConfig,
    GenomeInitializationConfig,
    SimulationConfig,
)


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


@dataclass(frozen=True)
class GenomeOutputPaths:
    """Absolute paths for a standalone genome initialization run."""

    root: Path
    genome_dir: Path
    profile_dir: Path
    logs_dir: Path
    config_file: Path
    log_file: Path

    @property
    def metadata_file(self) -> Path:
        return self.root / "metadata.json"


@dataclass(frozen=True)
class CloneCNAOutputPaths(OutputPaths):
    """One output root shared by the tree, genome and CNA profile writers."""

    genome_dir: Path
    profile_dir: Path

    @property
    def truth_dir(self) -> Path:
        return self.root / "truth"


def _initialize_root(outdir: Path) -> Path:
    root = outdir.resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except FileExistsError as error:
        raise NotADirectoryError(errno.ENOTDIR, "Output path is not a directory", root) from error

    if next(root.iterdir(), None) is not None:
        raise FileExistsError(errno.EEXIST, "Output directory is not empty", root)

    return root


def initialize_output(outdir: Path) -> OutputPaths:
    """Create the tree output layout in a new or empty directory."""
    root = _initialize_root(outdir)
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


def initialize_genome_output(outdir: Path) -> GenomeOutputPaths:
    """Create only the directories required for genome initialization."""
    root = _initialize_root(outdir)
    genome_dir = root / "genome"
    profile_dir = root / "profile"
    logs_dir = root / "logs"
    for directory in (genome_dir, profile_dir, logs_dir):
        directory.mkdir()
    return GenomeOutputPaths(
        root=root,
        genome_dir=genome_dir,
        profile_dir=profile_dir,
        logs_dir=logs_dir,
        config_file=root / "config.json",
        log_file=logs_dir / "simulation.log",
    )


def initialize_clone_cna_output(outdir: Path) -> CloneCNAOutputPaths:
    """Reserve one run directory and create its tree, genome and profile areas."""
    paths = initialize_output(outdir)
    genome_dir, profile_dir = paths.root / "genome", paths.root / "profile"
    genome_dir.mkdir()
    profile_dir.mkdir()
    return CloneCNAOutputPaths(
        root=paths.root, tree_dir=paths.tree_dir, logs_dir=paths.logs_dir,
        config_file=paths.config_file, log_file=paths.log_file,
        genome_dir=genome_dir, profile_dir=profile_dir,
    )


def save_config(
    config: SimulationConfig | CellTreeSimulationConfig | GenomeInitializationConfig | CloneCNASimulationConfig,
    path: Path,
) -> None:
    """Write a complete UTF-8 JSON snapshot to a new file."""
    snapshot = config.model_dump(mode="json")
    snapshot["output"]["outdir"] = str(config.output.outdir.resolve())
    if isinstance(config, (GenomeInitializationConfig, CloneCNASimulationConfig)):
        snapshot["genome"]["ref_genome"] = str(config.genome.ref_genome.resolve())
        if config.genome.snp_list is not None:
            snapshot["genome"]["snp_list"] = str(config.genome.snp_list.resolve())
    if isinstance(config, (SimulationConfig, CellTreeSimulationConfig, CloneCNASimulationConfig)) and (
        config.clone_tree.tree_newick is not None
    ):
        snapshot["clone_tree"]["tree_newick"] = str(config.clone_tree.tree_newick.resolve())

    contents = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(contents)
