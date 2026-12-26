# HCDSIM-Phylo

HCDSIM-Phylo is a standalone Python package based on HCDSIM for
cell-level CNA phylogenetic simulation.

## Project Status

The current release generates clone trees, assigns cell counts and writes
Newick, CSV, PDF and run metadata. The Python API also generates standalone
local cell trees. The API and CLI can attach these local trees to a clone
skeleton and save the full topology and observed-cell mapping.
Standalone genome initialization builds reference haplotypes, fixed genomic
bins and a diploid haplotype-specific copy number state.
The clone CNA workflow combines these inputs to simulate CNA evolution
across a clone tree and write clone copy-number profiles.

## Installation

Install HCDSIM-Phylo from `extensions/hcdsim-phylo` with Python 3.10 or later.

```powershell
python -m pip install .
```

For an editable development installation with the test and build tools, run
this from the same directory.

```powershell
python -m pip install -e ".[dev]"
```

## Usage

```powershell
hcdsim-phylo --help
hcdsim-phylo --version
hcdsim-phylo clone-tree --help
hcdsim-phylo clone-tree --outdir output/phase03_1_uniform --clone-no 6 --cell-no 1000 --random-seed 42
hcdsim-phylo clone-tree --outdir output/phase03_1_custom --clone-no 4 --cell-no 1000 --clone-proportion normal=0.1 --clone-proportion clone1=0.4 --clone-proportion clone2=0.3 --clone-proportion clone3=0.2 --random-seed 42
hcdsim-phylo clone-tree --outdir output/phase03_1_external --tree-newick input.newick --cell-no 1000 --clone-proportion normal=0.1 --clone-proportion clone1=0.6 --clone-proportion clone2=0.3 --random-seed 42
```

An external tree must be a single UTF-8 Newick tree rooted at `normal`, for
example `(clone1:0.20,clone2:0)normal:0;`. The input determines
topology, so random-tree size, depth, branching and balancing options are
ignored in this mode. The simulator validates all input branch lengths and
clears them, including any root length. Direct calls to the Newick parser and
serializer still preserve legal numeric lengths, explicit zero and missing lengths.
Deeply nested inputs can reach the Newick parser's recursion limit.

```python
from hcdsim_phylo.config import CloneTreeConfig, OutputConfig, SimulationConfig
from hcdsim_phylo.simulation import simulate_clone_tree

config = SimulationConfig(
    output=OutputConfig(outdir="output/phase03_1"),
    clone_tree=CloneTreeConfig(
        clone_no=4,
        cell_no=1000,
        clone_proportions={"normal": 0.1, "clone1": 0.4, "clone2": 0.3, "clone3": 0.2},
    ),
    random_seed=42,
)
root = simulate_clone_tree(config)
```

Each run requires a new or empty output directory. It contains `config.json`,
`metadata.json`, `logs/simulation.log`, and the three files
`tree/clone_tree.newick`, `tree/clone_nodes.csv` and `tree/clone_tree.pdf`.
The simulation writes topology and labels to Newick without numeric branch lengths.
CSV lists every node, its positive integer cell count and a blank `edge_length`.
Use standard Newick for input, including when converting legacy HCDSIM trees with
`:Ncells` values.
PDF labels depend on the fonts available on the machine. For Chinese labels,
the plot can fall back to installed fonts such as Microsoft YaHei or Noto Sans CJK SC.

`cell_no` is the total number of observed cells, including those assigned to
`normal`. The total must be at least the number of nodes. Allocation is uniform
by default. A custom map must give every node, including internal clones and
`normal`, a finite positive proportion. The sum must be within an absolute
tolerance of `1e-9` of 1. Use the actual node names for an external tree, and
quote any CLI argument containing spaces. The simulator normalizes the proportions
and assigns integer counts using the largest remainder method. Equal remainders
are resolved by ascending node ID. If any clone would receive zero cells, the
run fails. Increase the cell total or adjust the proportions.

Random trees contain exactly `--clone-no` nodes, including `normal`.
`--max-tree-depth` sets a target that the selected tree can exceed or fall short of.
The simulator considers up to 20 full candidates. It prefers fewer leaves that
meet the original HCDSIM pruning criterion, then a smaller depth difference,
then the earliest candidate. It keeps all nodes and stops early when the count
of those leaves is zero and the depth difference is within `--tree-depth-sigma`.
That leaf count describes the original pruning criterion and has limited
meaning as a measure of overall tree balance.

`--tree-balance-factor 0` disables that evaluation and ranks candidates by
depth alone.
`metadata.json` records the selection strategy, number of candidates, selected
candidate index (starting at 1), pruning candidate count, depth difference and
criteria outcomes. Selection fields are null for external Newick input. When
balance evaluation is disabled, its candidate count is zero and its outcome is null.
Metadata also records the branch length strategy, the allocation strategy, the
proportion source, normalized target proportions and assigned counts. The config
snapshot records the supplied proportions or null for the uniform default.

Phase 03.1 removes `tree_mode`, `jitter` and their CLI options. Direct callers use
`assign_cells_to_all_nodes(root, config)`. Allocation is deterministic for a given
tree and allocation configuration. Random topology uses the original stream
number 0, with a different draw sequence after removal of branch length
sampling. The same seed can therefore generate a different topology than in
Phase 02.1, even with balance evaluation disabled. Use the effective seed in
`metadata.json` to replay a run with the same version, input and software environment.

The clone tree algorithms and plot layout are adapted from the HCDSIM source
at commit `c0925e771d9075837b9521670b132e61d63071aa`. The original copyright
and permission notice are included in [LICENSE](LICENSE).

## Standalone local cell trees

```python
import numpy as np

from hcdsim_phylo.config import CellTreeConfig
from hcdsim_phylo.tree import generate_cell_tree
from hcdsim_phylo.tree.clone_tree import iter_nodes

config = CellTreeConfig(tree_alpha=10.0, tree_beta=10.0, max_node_children=4)
root = generate_cell_tree(num_cells=100, config=config, rng=np.random.default_rng(42))
observed = [node for node in iter_nodes(root) if node.node_type == "observed_cell"]
assert len(observed) == 100 and all(not node.children for node in observed)
```

`num_cells` is a positive Python integer. Every leaf represents one observed
cell. Internal nodes are `cell_ancestor` nodes with 2 to
`max_node_children` children. Setting the maximum to 2 gives a binary tree.
A single observed cell is represented by the root alone and uses no RNG draws.
The function uses the supplied NumPy generator. Recreating it with the same
seed, configuration and software environment reproduces the local tree.

The generator keeps HCDSIM's Beta-based ordered leaf selection, capped
geometric child count and Beta interval splits. It caps the final split to
reach the exact requested leaf count. The intervals are algorithmic attributes.
Node names and IDs are local to each tree. Local nodes have `cell_no=0`,
`clone_id=None` and `edge_length=None`.

Local trees model observed cells and their simplified ancestral topology.
This Python API runs in memory. It creates no simulation files and operates
independently of the clone-tree CLI.

## Full cell tree simulation

```powershell
hcdsim-phylo cell-tree --outdir output/phase03_3 --clone-no 6 --cell-no 1000 --cell-max-node-children 2 --random-seed 42
```

`cell-tree` accepts the same clone, allocation, external Newick and seed
options as `clone-tree`. Use `--cell-tree-alpha`, `--cell-tree-beta` and
`--cell-max-node-children` for local trees. An external Newick file supplies
the clone skeleton while the local settings apply to every clone.
Use `--render-full-tree-pdf` to write `tree/full_tree.pdf`. The PDF is off by
default. The rectangular tree uses clone colors, node shapes for the three
roles, and dashed lines for structural attachments. Horizontal steps show
topology only. The clone color key may continue on later pages.

```powershell
hcdsim-phylo cell-tree --outdir output/phase03_4 --clone-no 4 --cell-no 10 --random-seed 42 --render-full-tree-pdf --full-tree-label-mode all
```

`--full-tree-label-mode` accepts `clone` (default, clone founder names),
`all` (all node names), and `none` (keys only). It applies when PDF rendering
is enabled. Use `all` for small trees. Large plots keep every node and edge,
so marks can overlap even in a zoomed view.

```python
from hcdsim_phylo.config import (
    CellTreeConfig, CellTreeSimulationConfig, CloneTreeConfig, OutputConfig,
)
from hcdsim_phylo.simulation import simulate_cell_tree

result = simulate_cell_tree(CellTreeSimulationConfig(
    output=OutputConfig(outdir="output/phase03_3_api"),
    clone_tree=CloneTreeConfig(clone_no=6, cell_no=1000),
    cell_tree=CellTreeConfig(max_node_children=2),
    random_seed=42,
))
clone_root, full_root = result.clone_tree, result.full_tree
```

In Python, set `render_full_tree_pdf=True` and optionally
`full_tree_label_mode="all"` or `"none"` in `CellTreeSimulationConfig`.
To plot a previously integrated tree directly, pass it to the standalone
renderer with a new output path.

```python
from pathlib import Path

from hcdsim_phylo.tree.full_tree_visualization import draw_full_tree_to_pdf

draw_full_tree_to_pdf(full_root, Path("full_tree_review.pdf"), label_mode="clone")
```

The two returned trees have independent nodes and child lists. The full tree
preserves the clone skeleton and attaches one local tree to each clone,
including normal. Every full-tree leaf is an observed cell. Node names and
IDs are unique within the full tree, with clone IDs and names preserved.
Ownership is recorded by `clone_id`. Within a run each clone has its own
random stream, derived in clone ID order.

The existing clone outputs are written alongside `tree/full_tree.newick`,
`tree/full_tree_nodes.csv`, and `tree/observed_cells.csv`. The two new tables
are sorted by global node ID. Use the mapping table to identify observed
leaves and their clone IDs. The trees represent topology and have no
numeric branch lengths. The metadata includes the effective seed, the
local random-stream mapping and the observed and full-tree node counts.

For in-memory integration, import `integrate_cell_trees` from
`hcdsim_phylo.tree`. Pass an allocated, lengthless clone tree with at least
two founders rooted at `normal`, a `CellTreeConfig`, and a NumPy
`SeedSequence` as the parent of the per-clone streams.

## Genome initialization

```powershell
hcdsim-phylo genome-init --ref-genome input/hg38.fa --outdir output/genome --random-seed 42
hcdsim-phylo genome-init --ref-genome input/toy.fa --chromosomes chrA chrB --genome-version custom --centromere chrA=500 --centromere chrB=300 --bin-size 100 --outdir output/toy --random-seed 42
```

Supply one uncompressed DNA FASTA. The default selection is `chr1` through
`chr22` with 100,000 bp bins and HCDSIM's approximate hg38 arm division
positions. Chromosome names must match the FASTA exactly. The output follows
the selection order. Supply `--centromere NAME=POSITION` to override a
built-in position or define one for a custom chromosome.

You can pass `--snp-list` with a headerless four-column TSV containing
chromosome, 1-based position, allele1 and allele2. Without that input,
`--snp-ratio` controls random candidate density. In both modes, `--heho-ratio`
controls the probability of attempting a single-haplotype substitution at an
unambiguous candidate base. The phase CSV contains actual differences only.

```python
from hcdsim_phylo.config import GenomeConfig, GenomeInitializationConfig, OutputConfig
from hcdsim_phylo.simulation import initialize_genome

result = initialize_genome(GenomeInitializationConfig(
    output=OutputConfig(outdir="output/genome_api"),
    genome=GenomeConfig(ref_genome="input/hg38.fa"),
    random_seed=42,
))
```

Use a new or empty output directory. The run writes the full selected
haplotypes, chromosome and bin tables, and SNP phases under `genome/`.
`profile/normal_cn.npy` is an `int32` array shaped `(n_bins, 2)` with the
maternal column first, paternal second and one copy on each at every bin.
Bin coordinates are 1-based and inclusive. Zero-based bin IDs align the
rows of `bins.csv`, `result.reference_heterozygous` and `result.normal_cn`.
`metadata.json` records the effective seed and input file digests.

## Clone-level CNA evolution

```powershell
hcdsim-phylo clone-cna --ref-genome input/hg38.fa --clone-no 6 --cell-no 60 --outdir output/clone_cna --random-seed 42
hcdsim-phylo clone-cna --ref-genome input/hg38.fa --tree-newick input/clones.newick --cell-no 60 --wgd --max-ploidy 7 --outdir output/clone_cna_wgd --random-seed 42
```

Use a new or empty output directory. The random-tree clone count includes
`normal`. An external Newick rooted at `normal` supplies the actual clone
count and child order. `--cell-no` allocates quotas to the clones.
`--chrom-cna-no` defaults to 2 and must fit the selected chromosome count.
`--weights` and `--lambdas` accept comma-separated Poisson mixture settings.

With `--wgd`, the first child of `normal` receives the initial WGD state.
For example, `--max-ploidy 7` sets three copies per haplotype, which requires
`--max-cna-value` of at least 6. The workflow simulates one breadth-first
round and then records mirrored CN patterns. An empty mirror table is a
valid result.

```python
from hcdsim_phylo.config import CloneCNASimulationConfig, CloneTreeConfig, GenomeConfig, OutputConfig
from hcdsim_phylo.simulation import simulate_clone_cna

config = CloneCNASimulationConfig(
    output=OutputConfig(outdir="output/clone_cna_api"),
    clone_tree=CloneTreeConfig(clone_no=6, cell_no=60),
    genome=GenomeConfig(ref_genome="input/hg38.fa"),
    random_seed=42,
)
result = simulate_clone_cna(config)
root_state = result.clone_states[result.clone_tree.id]
```

The run writes the existing clone tree files under `tree/`, the genome
initialization files under `genome/`, and the diploid input under
`profile/normal_cn.npy`. The additional files under `profile/` are:

| File | Content |
| --- | --- |
| `clone_cna_profile.csv` | `Chromosome,Start,End` followed by maternal\|paternal CN for each clone in BFS order |
| `clone_maternal_cna_matrix.csv` | `chrom:start-end` row indices and `<clone>_maternal_cnas` columns |
| `clone_paternal_cna_matrix.csv` | The same row indices and `<clone>_paternal_cnas` columns |
| `clone_changes.csv` | Seven-field parent-to-child changes in BFS order |
| `mirrored_subclonal_cnas.csv` | Clone pairs with mirrored haplotype-specific CN and their merged intervals |

Coordinates are 1-based and inclusive. The in-memory result exposes
independent states by clone node ID, including each edge's changes and
the clone's reservation labels. `metadata.json` records the tree source,
effective seed, random-stream keys, WGD state, and mirror statistics.

## Cell-level CNA evolution in memory

Use `simulate_cell_cna_states()` with a full tree and the clone CNA states
prepared from the same clone skeleton and genome layout. The function
returns independent states for every local ancestor and observed cell,
keyed by node ID. Its edge changes identify the actual parent and child.
The clone states remain available through the original clone result.

```python
import numpy as np

from hcdsim_phylo.cell_evolution import simulate_cell_cna_states
from hcdsim_phylo.config import CellCNAEventConfig, CellTreeConfig
from hcdsim_phylo.tree import integrate_cell_trees

# config and result are from the clone CNA API example above.
full_tree = integrate_cell_trees(
    result.clone_tree, CellTreeConfig(),
    np.random.SeedSequence(config.random_seed, spawn_key=(2,)),
)
cell_states = simulate_cell_cna_states(
    full_tree, result.clone_states, result.genome.layout,
    result.genome.reference_heterozygous, CellCNAEventConfig(), config.cna_state,
    np.random.default_rng(np.random.SeedSequence(config.random_seed, spawn_key=(5,))),
)
```

Use the same effective seed as the clone run. If the clone run omitted
the seed, take its value from `metadata.json`. The cell event configuration
sets the base candidate probability, deletion probability, geometric copy
parameter, and Poisson mixture weights and means. Tumor lineage edges
inherit their direct parent's CN and reservation history. Attachment edges
and the normal lineage pass their state through by copying it.

## Complete clone and cell CNA simulation

With a local hg38 FASTA and a new or empty output directory, run:

```powershell
hcdsim-phylo simulate --ref-genome input/hg38.fa --clone-no 6 --cell-no 100 --random-seed 42 --outdir output/full_cna
```

Use `--tree-newick input/clones.newick` to supply a clone tree rooted at
`normal`. Clone and cell event settings are independent. For example,
`--clone-cna-prob 0.04 --cell-cna-prob 0.02` sets the two base candidate
probabilities. Both levels accept prefixed `del-prob`, `cna-copy-param`,
`weights` and `lambdas` options. Chromosome CNA, dedicated LOH and initial WGD
options use the clone prefix. Both levels share `--max-cna-value`. Run
`hcdsim-phylo simulate --help` for all options.

Mirror retry is enabled by default. The simulator runs both CNA levels per
round and accepts the first round with at least three distinct merged
physical mirror intervals. After four rounds it accepts the fourth even
if the score is below three. Use `--no-mirror-retry` to accept the first
round and still write its mirror table. Metadata records the effective
seed, per-round scores, accepted round and acceptance reason.

Complete simulation builds the reference haplotypes and saves SNP phases
and bin heterozygosity on every run. Add `--write-haplotype-fasta` to save
`genome/reference_maternal.fasta` and `genome/reference_paternal.fasta`.
For Python runs, set `write_haplotype_fasta=True` in `CNASimulationConfig`.
With the default setting, `result.genome.maternal_fasta` and
`result.genome.paternal_fasta` are both `None`. The `genome-init` and
`clone-cna` commands still save both FASTAs by default.

```python
from hcdsim_phylo.config import (
    CellCNAEventConfig, CloneTreeConfig, CNAEventConfig, CNASimulationConfig, GenomeConfig, OutputConfig,
)
from hcdsim_phylo.simulation import simulate_cna

result = simulate_cna(CNASimulationConfig(
    output=OutputConfig(outdir="output/full_cna_api"),
    clone_tree=CloneTreeConfig(clone_no=6, cell_no=100),
    genome=GenomeConfig(ref_genome="input/hg38.fa"),
    clone_cna=CNAEventConfig(cna_prob=0.04),
    cell_cna=CellCNAEventConfig(cna_prob=0.02),
    random_seed=42,
))
print(result.effective_seed, result.retry.accepted_round, result.retry.acceptance_reason)
```

The result contains both trees and a shared genome. The accepted founder
and local states are keyed by node ID in `result.clone_states` and
`result.cell_states`. The following files complement the existing tree,
genome, clone profile and configuration outputs.

| File | Format and order |
| --- | --- |
| `profile/cell_cna_profile.csv` | `Chromosome,Start,End`, then maternal\|paternal CN by cell in `observed_cells.csv` order |
| `profile/cell_maternal_cna_matrix.csv`, `profile/cell_paternal_cna_matrix.csv` | Empty index header, `chr:start-end` row labels, original cell names and integer CN |
| `profile/cell_changes.csv` | Direct incoming-edge records for local ancestors and observed cells in full-tree BFS order |
| `truth/full_tree_changes.csv` | Direct edge records for the entire tree in full-tree BFS order, including clone edges |
| `truth/ancestor_cn.npy`, `truth/ancestor_nodes.csv` | `int32` array with axes ancestor in full-tree BFS order, global bin, haplotype (maternal, paternal). The mapping identifies each array row by its true node ID, name and clone ID. |

All CN matrices follow `bins.csv` row order. Observed columns include
normal cells, which remain diploid, and exclude founders and ancestors.
The three change tables use `Parent,Child,Haplotype,Type,Segment,Length,Change`.
The cell table identifies each immediate parent, whereas original HCDSIM
reports additional cell changes relative to the clone. Use `--no-ancestor-cn`
to omit the two ancestor files while retaining all local states in the
Python result. Use `--render-full-tree-pdf` for an optional full-tree PDF.

The tree files preserve the original simulation topology with no numeric
branch lengths. The saved files support replay of copy numbers. Reservation
labels are available in the in-memory API result. A new run uses the recorded
effective seed and its input configuration.
A successful file replay verifies engineering consistency. Biological
validity and parameter calibration require separate evaluation.

From the extension root, create a small FASTA in a fresh temporary directory,
simulate 24 cells, and replay the saved files.

```powershell
$example = Join-Path ([System.IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $example | Out-Null
$reference = Join-Path $example 'toy.fa'
@('>toyA', ('ACGT' * 250), '>toyB', ('TGCA' * 250)) | Set-Content -LiteralPath $reference -Encoding ascii
$run = Join-Path $example 'run'
hcdsim-phylo simulate --ref-genome $reference --chromosomes toyA toyB `
    --genome-version custom --centromere toyA=500 --centromere toyB=500 --bin-size 10 `
    --clone-no 4 --cell-no 24 --clone-chrom-cna-no 1 --clone-loh-cna-no 2 `
    --snp-ratio 0.02 --random-seed 42 --no-mirror-retry --outdir $run
python tests/cna_simulation_replay.py $run
```

## Plot observed-cell CNA profiles

Generate heatmaps from an existing `simulate` output directory. The default
writes both PNGs and `cell_heatmap_order.csv` under `visualization/` in the
input directory.

```powershell
hcdsim-phylo plot-cell-cna --input-dir output/simulation
hcdsim-phylo plot-cell-cna --input-dir output/simulation --chromosomes chr1 chr2 --format pdf --outdir output/chr1_chr2
hcdsim-phylo plot-cell-cna --input-dir output/simulation --mode total --cell-order matrix --outdir output/matrix_order
```

The plots are `cell_total_cn_heatmap` and `cell_haplotype_cn_heatmap`. The
second places maternal CN above paternal CN with the same cells, bins, and
haplotype color scale. `--mode` accepts `total`, `haplotype`, or `both`.
`--format` accepts `png` or `pdf`, with raster heatmap panels in PDF. Use
`--dpi`, `--fig-width`, and `--fig-height` for export size. Defaults are
300 DPI, 18 inches wide, and an automatic figure height. Existing output
files are protected and separate output directories can hold multiple views.
The order CSV records the displayed zero-based row index and the original
cell name, node ID, clone ID, and clone name.

Both order modes group rows by true clone in clone-tree breadth-first order.
By default `--cell-order tree` uses depth-first leaf order within each clone's
local cell tree. `--cell-order matrix` keeps original matrix column order
within each clone. Both use simulation truth for clone membership. No clone
assignment or tree inference is performed.

Required files are `config.json`, `profile/cell_cna_profile.csv`,
`genome/bins.csv`, `tree/clone_nodes.csv`, and `tree/observed_cells.csv`.
Tree order also requires `tree/full_tree_nodes.csv` and
`tree/full_tree.newick`. The original reference FASTA and other truth files
are optional for plotting. The command validates all matrix rows even for a
chromosome subset.

```python
from hcdsim_phylo.cell_cna_visualization import plot_cell_cna
from hcdsim_phylo.config import CellCNAPlotConfig

result = plot_cell_cna(CellCNAPlotConfig(
    input_dir="output/simulation",
    outdir="output/chr1_chr2",
    chromosomes=["chr1", "chr2"],
))
print(result.total_heatmap, result.order_file)
```

Total CN = 2 and haplotype CN = 1 are neutral. Losses use blue and gains
use red. The discrete colors are fixed across datasets, including WGD
lineages. Legal values above 10 share a labeled high-CN color. All selected
bins retain their original genomic order and data values. A whole-genome
image may have fewer pixels than bins and can hide short segments. Select
chromosomes or increase the export resolution to inspect local detail.
