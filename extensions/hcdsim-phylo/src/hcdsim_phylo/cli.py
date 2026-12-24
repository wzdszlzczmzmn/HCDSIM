import argparse
from pathlib import Path

from . import __version__
from .config import (
    CellTreeSimulationConfig,
    GenomeInitializationConfig,
    SimulationConfig,
)
from .config.simulation import DEFAULT_FULL_TREE_LABEL_MODE, FULL_TREE_LABEL_MODES


def _parse_clone_proportion(item: str) -> tuple[str, float]:
    name, separator, value = item.rpartition("=")
    if not separator or not name.strip() or not value.strip():
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    try:
        return name, float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid proportion value for {name!r}: {value!r}") from exc


def _add_clone_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--outdir", type=Path, help="Output directory")
    parser.add_argument("--clone-no", type=int, help="Exact random-tree node count, including normal")
    parser.add_argument(
        "--cell-no", type=int, help="Total observed cells, including normal and at least one per clone",
    )
    parser.add_argument("--tree-alpha", type=float, help="Beta splitting shape parameter alpha")
    parser.add_argument("--tree-beta", type=float, help="Beta splitting shape parameter beta")
    parser.add_argument("--max-tree-depth", type=int, help="Target depth for random trees")
    parser.add_argument(
        "--tree-depth-sigma", type=float,
        help="Depth tolerance for early stopping when the pruning candidate count is zero",
    )
    parser.add_argument("--max-node-children", type=int, help="Maximum children in random trees")
    parser.add_argument(
        "--tree-balance-factor", type=float,
        help="Threshold factor for scoring random trees without pruning (0 disables balance scoring)",
    )
    parser.add_argument(
        "--clone-proportion", dest="clone_proportions", action="append", type=_parse_clone_proportion,
        metavar="NAME=VALUE",
        help=(
            "Repeat for every clone, including normal. Values must be finite and positive and sum "
            "to 1 within 1e-9 (default: uniform). Largest remainder allocation breaks ties by "
            "ascending node ID and rejects any allocation with a zero-cell clone."
        ),
    )
    parser.add_argument(
        "--tree-newick", type=Path,
        help="External Newick tree rooted at normal. Branch lengths are validated, then cleared.",
    )
    parser.add_argument("--random-seed", type=int, help="Seed for reproducible simulation")


def _parse_centromere(item: str) -> tuple[str, int]:
    name, separator, position = item.rpartition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError("expected NAME=POSITION")
    try:
        return name, int(position)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer position for {name!r}") from exc


def _add_genome_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ref-genome", type=Path, required=True, help="Uncompressed reference DNA FASTA")
    parser.add_argument("--chromosomes", nargs="+", help="Exact FASTA names in output order (default: chr1 through chr22)")
    parser.add_argument("--genome-version", help="Centromere table from hg19, hg38 (default) or custom")
    parser.add_argument(
        "--centromere", action="append", type=_parse_centromere, metavar="NAME=POSITION",
        help="1-based centromere position. Repeat for different chromosomes.",
    )
    parser.add_argument("--bin-size", type=int, help="Bin size in bp (default: 100000)")
    parser.add_argument(
        "--snp-list", type=Path, help="Headerless SNP TSV with chromosome, 1-based position, allele1 and allele2",
    )
    parser.add_argument("--snp-ratio", type=float, help="Random candidate SNP proportion")
    parser.add_argument("--heho-ratio", type=float, help="Probability of attempting a heterozygous substitution")
    parser.add_argument("--max-cna-value", type=int, help="Per-bin total copy-number limit")
    parser.add_argument("--outdir", type=Path, help="New or empty output directory")
    parser.add_argument("--random-seed", type=int, help="Seed for reproducible initialization")


def _run_genome_command(parser: argparse.ArgumentParser, arguments: dict) -> None:
    settings = {}
    if "outdir" in arguments:
        settings["output"] = {"outdir": arguments.pop("outdir")}
    if "random_seed" in arguments:
        settings["random_seed"] = arguments.pop("random_seed")
    if "max_cna_value" in arguments:
        settings["cna_state"] = {"max_cna_value": arguments.pop("max_cna_value")}
    if "centromere" in arguments:
        centromeres = {}
        for name, position in arguments.pop("centromere"):
            if name in centromeres:
                parser.error(f"duplicate --centromere for {name!r}")
            centromeres[name] = position
        arguments["centromeres"] = centromeres
    settings["genome"] = arguments
    try:
        config = GenomeInitializationConfig.model_validate(settings)
        from .simulation import initialize_genome

        initialize_genome(config)
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        parser.error(str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hcdsim-phylo",
        description="Cell-level CNA phylogenetic simulation extension for HCDSIM",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    clone_tree = commands.add_parser(
        "clone-tree",
        help="Simulate a clone tree or load an external Newick tree",
        description=(
            "Build a clone tree and allocate cells. With --tree-newick, "
            "the supplied topology replaces all random topology controls."
        ),
        argument_default=argparse.SUPPRESS,
    )
    cell_tree = commands.add_parser(
        "cell-tree",
        help="Simulate a full cell tree from a random or external clone tree",
        description=(
            "Allocate cells and attach one local cell tree per clone. "
            "An external Newick tree replaces only the clone topology. "
            "Use a new or empty output directory."
        ),
        argument_default=argparse.SUPPRESS,
    )
    _add_clone_options(clone_tree)
    _add_clone_options(cell_tree)
    cell_tree.add_argument("--cell-tree-alpha", type=float, help="Local Beta splitting shape parameter alpha")
    cell_tree.add_argument("--cell-tree-beta", type=float, help="Local Beta splitting shape parameter beta")
    cell_tree.add_argument("--cell-max-node-children", type=int, help="Maximum children in each local cell tree")
    cell_tree.add_argument(
        "--render-full-tree-pdf", action="store_true", help="Render the optional full tree PDF (off by default)",
    )

    cell_tree.add_argument(
        "--full-tree-label-mode", choices=FULL_TREE_LABEL_MODES,
        help=f"Node labels for the optional full tree PDF (default: {DEFAULT_FULL_TREE_LABEL_MODE})",
    )
    genome_init = commands.add_parser(
        "genome-init",
        help="Build reference haplotypes, fixed bins and a diploid CN state",
        argument_default=argparse.SUPPRESS,
    )
    _add_genome_options(genome_init)

    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    if command is None:
        return
    if command == "genome-init":
        _run_genome_command(genome_init, arguments)
        return

    run_parser = cell_tree if command == "cell-tree" else clone_tree
    settings = {}
    if "outdir" in arguments:
        settings["output"] = {"outdir": arguments.pop("outdir")}
    for field in ("random_seed", "render_full_tree_pdf", "full_tree_label_mode"):
        if field in arguments:
            settings[field] = arguments.pop(field)
    if command == "cell-tree":
        local_options = ("cell_tree_alpha", "cell_tree_beta", "cell_max_node_children")
        settings["cell_tree"] = {name[5:]: arguments.pop(name) for name in local_options if name in arguments}
    if "clone_proportions" in arguments:
        proportions = {}
        for name, value in arguments["clone_proportions"]:
            if name in proportions:
                run_parser.error(f"duplicate --clone-proportion for {name!r}")
            proportions[name] = value
        arguments["clone_proportions"] = proportions
    settings["clone_tree"] = arguments
    try:
        if command == "cell-tree":
            config = CellTreeSimulationConfig.model_validate(settings)
            from .simulation import simulate_cell_tree

            simulate_cell_tree(config)
        else:
            clone_config = SimulationConfig.model_validate(settings)
            from .simulation import simulate_clone_tree

            simulate_clone_tree(clone_config)
    except (OSError, ValueError, ArithmeticError) as exc:
        run_parser.error(str(exc))
    except RuntimeError as exc:
        if command != "cell-tree":
            raise
        run_parser.error(str(exc))


if __name__ == "__main__":
    main()
