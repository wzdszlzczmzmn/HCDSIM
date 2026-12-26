import argparse
from pathlib import Path

from . import __version__
from .config import (
    CellCNAEventConfig,
    CellCNAPlotConfig,
    CellTreeSimulationConfig,
    CloneCNASimulationConfig,
    CNAEventConfig,
    CNASimulationConfig,
    GenomeConfig,
    GenomeInitializationConfig,
    SimulationConfig,
)
from .config.simulation import DEFAULT_FULL_TREE_LABEL_MODE, FULL_TREE_LABEL_MODES
from .config.visualization import CELL_ORDERS, PLOT_FORMATS, PLOT_MODES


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


def _add_genome_options(parser: argparse.ArgumentParser, *, include_run_options: bool = True) -> None:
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
    if include_run_options:
        parser.add_argument("--outdir", type=Path, help="New or empty output directory")
        parser.add_argument("--random-seed", type=int, help="Seed for reproducible initialization")


def _take_genome_settings(parser: argparse.ArgumentParser, arguments: dict, settings: dict) -> None:
    if "max_cna_value" in arguments:
        settings["cna_state"] = {"max_cna_value": arguments.pop("max_cna_value")}
    if "centromere" in arguments:
        centromeres = {}
        for name, position in arguments.pop("centromere"):
            if name in centromeres:
                parser.error(f"duplicate --centromere for {name!r}")
            centromeres[name] = position
        arguments["centromeres"] = centromeres
    settings["genome"] = {field: arguments.pop(field) for field in GenomeConfig.model_fields if field in arguments}


def _run_genome_command(parser: argparse.ArgumentParser, arguments: dict) -> None:
    settings = {}
    if "outdir" in arguments:
        settings["output"] = {"outdir": arguments.pop("outdir")}
    if "random_seed" in arguments:
        settings["random_seed"] = arguments.pop("random_seed")
    _take_genome_settings(parser, arguments, settings)
    try:
        config = GenomeInitializationConfig.model_validate(settings)
        from .simulation import initialize_genome

        initialize_genome(config)
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        parser.error(str(exc))


def _parse_weights(value: str) -> list[float]:
    return [float(part) for part in value.split(",")]


def _parse_lambdas(value: str) -> list[int]:
    return [int(part) for part in value.split(",")]


def _add_cna_sampling_options(parser: argparse.ArgumentParser, prefix: str) -> None:
    parser.add_argument(f"--{prefix}cna-prob", type=float, help="Ordinary CNA candidate probability")
    parser.add_argument(f"--{prefix}del-prob", type=float, help="Probability for deletion sampling")
    parser.add_argument(f"--{prefix}cna-copy-param", type=float, help="Geometric copy-number sampling parameter")
    parser.add_argument(f"--{prefix}weights", type=_parse_weights, help="Comma-separated Poisson mixture weights")
    parser.add_argument(f"--{prefix}lambdas", type=_parse_lambdas, help="Comma-separated Poisson means in bins")


def _add_clone_cna_options(parser: argparse.ArgumentParser, prefix: str = "") -> None:
    _add_cna_sampling_options(parser, prefix)
    parser.add_argument(f"--{prefix}chrom-cna-no", type=int, help="Number of chromosome CNA requests")
    parser.add_argument(f"--{prefix}chrom-arm-rate", type=float, help="Probability of choosing a chromosome arm")
    parser.add_argument(f"--{prefix}loh-cna-no", type=int, help="Number of dedicated LOH requests")
    parser.add_argument(f"--{prefix}wgd", action="store_true", help="Initialize WGD at the first tumor clone in BFS order")
    parser.add_argument(f"--{prefix}max-ploidy", type=int, help="Requested initial WGD ploidy, rounded down to an even value")


def _add_cell_tree_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cell-tree-alpha", type=float, help="Local Beta splitting shape parameter alpha")
    parser.add_argument("--cell-tree-beta", type=float, help="Local Beta splitting shape parameter beta")
    parser.add_argument("--cell-max-node-children", type=int, help="Maximum children in each local cell tree")
    parser.add_argument(
        "--render-full-tree-pdf", action="store_true", help="Render the optional full tree PDF (off by default)",
    )

    parser.add_argument(
        "--full-tree-label-mode", choices=FULL_TREE_LABEL_MODES,
        help=f"Node labels for the optional full tree PDF (default: {DEFAULT_FULL_TREE_LABEL_MODE})",
    )


def _add_plot_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-dir", type=Path, required=True, help="Completed simulate output directory")
    parser.add_argument("--outdir", type=Path, help="Output directory (default: input-dir/visualization)")
    parser.add_argument("--mode", choices=PLOT_MODES, help="Heatmaps to write (default: both)")
    parser.add_argument("--cell-order", choices=CELL_ORDERS,
                        help="Order within each true clone: local-tree DFS (default) or matrix column order")
    parser.add_argument("--chromosomes", nargs="+", help="Exact names to include, shown in original bin order")
    parser.add_argument("--format", choices=PLOT_FORMATS, help="Image format (default: png)")
    parser.add_argument("--dpi", type=int, help="Raster resolution (default: 300)")
    parser.add_argument("--fig-width", type=float, help="Total figure width in inches (default: 18)")
    parser.add_argument("--fig-height", type=float, help="Total figure height in inches (default: automatic)")


def _run_plot_command(parser: argparse.ArgumentParser, arguments: dict) -> None:
    from .cell_cna_visualization import plot_cell_cna

    try:
        result = plot_cell_cna(CellCNAPlotConfig.model_validate(arguments))
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        parser.error(str(exc))
    except MemoryError:
        parser.error("Not enough memory to render the heatmap; reduce DPI or select fewer chromosomes")
    print(f"{result.n_cells} cells, {result.n_bins} bins, {result.cell_order} order, {result.format.upper()}")
    for path in (result.total_heatmap, result.haplotype_heatmap, result.order_file):
        if path is not None:
            print(path)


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
    _add_cell_tree_options(cell_tree)
    genome_init = commands.add_parser(
        "genome-init",
        help="Build reference haplotypes, fixed bins and a diploid CN state",
        argument_default=argparse.SUPPRESS,
    )
    _add_genome_options(genome_init)
    clone_cna = commands.add_parser(
        "clone-cna",
        help="Simulate one round of CNA evolution on a clone tree",
        description=(
            "Simulate one clone CNA round and detect mirrored CN without retrying. "
            "Coordinates are 1-based and inclusive. --cell-no allocates clone quotas only. "
            "An external Newick tree supplies the actual clone count."
        ),
        argument_default=argparse.SUPPRESS,
    )
    _add_clone_options(clone_cna)
    _add_genome_options(clone_cna, include_run_options=False)
    _add_clone_cna_options(clone_cna)
    simulate = commands.add_parser(
        "simulate",
        help="Simulate clone and cell CNA, observed profiles and full-tree ground truth",
        description=(
            "Run complete CNA simulation on a random or external clone tree. "
            "Mirror retry accepts the first of up to four rounds with at least three distinct mirror intervals, "
            "or the fourth round if the threshold is never reached."
        ),
        argument_default=argparse.SUPPRESS,
    )
    _add_clone_options(simulate)
    _add_cell_tree_options(simulate)
    _add_genome_options(simulate, include_run_options=False)
    _add_clone_cna_options(simulate, "clone-")
    _add_cna_sampling_options(simulate, "cell-")
    simulate.add_argument(
        "--no-mirror-retry", dest="mirror_retry", action="store_false",
        help="Accept the first CNA round and still report mirrored CNA",
    )
    simulate.add_argument(
        "--no-ancestor-cn", dest="write_ancestor_cn", action="store_false",
        help="Omit the ancestor NPY and mapping CSV",
    )
    simulate.add_argument(
        "--write-haplotype-fasta", action="store_true",
        help="Save both reference haplotypes as FASTA (off by default). SNP phases are always saved.",
    )
    plot = commands.add_parser(
        "plot-cell-cna", help="Plot observed-cell CNA profiles from an existing simulation",
        description="Plot absolute CN with true clone groups. Existing files are protected. "
                    "Whole-genome images can hide short CNA segments at the chosen resolution. "
                    "Copy numbers above 10 share a labeled high-CN color.",
        argument_default=argparse.SUPPRESS,
    )
    _add_plot_options(plot)

    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    if command is None:
        return
    if command == "genome-init":
        _run_genome_command(genome_init, arguments)
        return
    if command == "plot-cell-cna":
        _run_plot_command(plot, arguments)
        return

    run_parser = {
        "clone-tree": clone_tree, "cell-tree": cell_tree, "clone-cna": clone_cna, "simulate": simulate,
    }[command]
    settings = {}
    if "outdir" in arguments:
        settings["output"] = {"outdir": arguments.pop("outdir")}
    for field in (
        "random_seed", "render_full_tree_pdf", "full_tree_label_mode", "mirror_retry", "write_ancestor_cn",
        "write_haplotype_fasta",
    ):
        if field in arguments:
            settings[field] = arguments.pop(field)
    if command in {"cell-tree", "simulate"}:
        local_options = ("cell_tree_alpha", "cell_tree_beta", "cell_max_node_children")
        settings["cell_tree"] = {name[5:]: arguments.pop(name) for name in local_options if name in arguments}
    if command in {"clone-cna", "simulate"}:
        _take_genome_settings(run_parser, arguments, settings)
    if command == "simulate":
        for prefix, model in (("clone", CNAEventConfig), ("cell", CellCNAEventConfig)):
            settings[f"{prefix}_cna"] = {
                field: arguments.pop(f"{prefix}_{field}")
                for field in model.model_fields if f"{prefix}_{field}" in arguments
            }
    elif command == "clone-cna":
        settings["clone_cna"] = {
            field: arguments.pop(field) for field in CNAEventConfig.model_fields if field in arguments
        }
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
        elif command == "simulate":
            cna_config = CNASimulationConfig.model_validate(settings)
            from .simulation import simulate_cna

            simulate_cna(cna_config)
        elif command == "clone-cna":
            clone_cna_config = CloneCNASimulationConfig.model_validate(settings)
            from .simulation import simulate_clone_cna

            simulate_clone_cna(clone_cna_config)
        else:
            clone_config = SimulationConfig.model_validate(settings)
            from .simulation import simulate_clone_tree

            simulate_clone_tree(clone_config)
    except (OSError, ValueError, ArithmeticError) as exc:
        run_parser.error(str(exc))
    except RuntimeError as exc:
        if command == "clone-tree":
            raise
        run_parser.error(str(exc))


if __name__ == "__main__":
    main()
