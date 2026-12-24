import argparse
from pathlib import Path

from . import __version__
from .config import SimulationConfig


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
    _add_clone_options(clone_tree)

    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    if command is None:
        return

    settings = {}
    if "outdir" in arguments:
        settings["output"] = {"outdir": arguments.pop("outdir")}
    if "random_seed" in arguments:
        settings["random_seed"] = arguments.pop("random_seed")
    if "clone_proportions" in arguments:
        proportions = {}
        for name, value in arguments["clone_proportions"]:
            if name in proportions:
                clone_tree.error(f"duplicate --clone-proportion for {name!r}")
            proportions[name] = value
        arguments["clone_proportions"] = proportions
    settings["clone_tree"] = arguments
    try:
        config = SimulationConfig.model_validate(settings)
        from .simulation import simulate_clone_tree

        simulate_clone_tree(config)
    except (OSError, ValueError, ArithmeticError) as exc:
        clone_tree.error(str(exc))


if __name__ == "__main__":
    main()
