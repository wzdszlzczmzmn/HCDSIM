import argparse

from . import __version__


def main():
    parser = argparse.ArgumentParser(
        prog="hcdsim-phylo",
        description=(
            "Cell-level CNA phylogenetic "
            "simulation extension for HCDSIM"
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    parser.parse_args()


if __name__ == "__main__":
    main()
