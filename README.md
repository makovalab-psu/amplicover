# Amplicover

Amplicon identification tool for vertebrate sex chromosomes based on k-mers, under development in the [Makova Lab](https://github.com/makovalab-psu)

> **Note:** This tool is currently under active development.



## Dependencies
- Python >= 3.13
- [Meryl 1.0](https://github.com/marbl/meryl/releases/tag/v1.0)
- [minimap2](https://github.com/lh3/minimap2)
- samtools
- bedtools
- R


## Installation
```bash
git clone https://github.com/makovalab-psu/amplicover.git
cd amplicover

# 1. dryrun
mamba create -n amplicover_test --dry-run python=3.13 pandas=2.3.1 numpy=2.2.6 numba=0.61.2 pysam=0.23.3 python-edlib=1.3.9 tqdm=4.67.1 scipy=1.17.1 matplotlib=3.10.8 rapidfuzz=3.14.5 hdbscan=0.8.42 scikit-learn=1.8.0 ruptures=1.1.10 htslib=1.23.1 sibeliaz=1.2.7 maf2synteny=1.2 -c conda-forge -c bioconda --strict-channel-priority

# 2. build
mamba create -n amplicover_env python=3.13 pandas=2.3.1 numpy=2.2.6 numba=0.61.2 pysam=0.23.3 python-edlib=1.3.9 tqdm=4.67.1 scipy=1.17.1 matplotlib=3.10.8 rapidfuzz=3.14.5 hdbscan=0.8.42 scikit-learn=1.8.0 ruptures=1.1.10 htslib=1.23.1 sibeliaz=1.2.7 maf2synteny=1.2 -c conda-forge -c bioconda --strict-channel-priority

# If dependency resolution fails with strict channel priority, retry the same command with --no-channel-priority instead of --strict-channel-priority.

mamba activate amplicover_env
```

Meryl **1.0**, minimap2, samtools, bedtools, and R (`Rscript`) must be installed separately and available in your `$PATH`.


```bash
# Add to PATH if installed in a custom location
export PATH=/path/to/meryl-1.0/bin:$PATH
export PATH=/path/to/minimap2:$PATH
export PATH=/path/to/samtools/bin:$PATH
export PATH=/path/to/bedtools/bin:$PATH
export PATH=/path/to/R/bin:$PATH
```

```bash
# Alternatively, load modules if available on your HPC system
module load samtools bedtools R
```

Module names may differ between HPC systems.


## Usage

Add the `amplicover/` directory to your PATH:
```bash
export PATH=/path/to/amplicover:$PATH
```

Run each module separately. Use `amplicover <subcommand> -h` for its options.

### Region classification
```bash
amplicover region -t <target.fasta> -q <comparison.fasta> [-o region_out] [-p 4] [-m 10] [-e]
```

`-t` is the chromosome being annotated. `-q` is the comparison chromosome. `-e` estimates classification boundaries with a 2D GMM. Without `-e`, thresholds are set by `-Q` (shared k-mer fraction, default 0.70), `-M` (single-copy k-mer fraction, default 0.25) and `-A` (mean k-mer multiplicity, default 200).

### Tandem arrays

#### Step 1: Compute K-mer distance
```bash
amplicover array-db [-d <asm.meryl>] [-o k-dist.tsv] [-t 4] [-m 20] <asm.fasta>
```

The output path is optional; the default is `<fasta_basename>.kdist.tsv` in the current directory. If the Meryl database does not exist, `array-db` builds it automatically (`-k`, default 21).

#### Step 2: Identify tandem arrays
```bash
amplicover array [-o output.bed] <k-dist.tsv> <asm.fasta>
```

### Palindromic arrays

#### Step 1: Compute canonical K-mer distances
```bash
samtools faidx <asm.fasta>
amplicover palarr-db [-d <asm.meryl>] [-p <prefix>] [-t 4] [-m 20] <asm.fasta>
```

#### Step 2: Identify palindromic arrays
```bash
amplicover palarr [-R <chr:start-end>] [-p <prefix>] [-t 4] [-o palarr_out] <asm.fasta> <F.smooth.bedGraph> <R.smooth.bedGraph>
```

Use the sequence name and candidate region for `<chr:start-end>` (0-based, half-open). Arm remapping, copy-number estimation and tiling run on the specified region, or on the whole chromosome if `-R` is omitted.

### Examples

#### 1. Region classification
```bash
amplicover region -t target.fasta -q comparison.fasta -o region_out -p 4 -m 10 -e
```

#### 2. Tandem arrays
```bash
amplicover array-db -d asm.meryl -o k-dist.tsv -t 4 -m 20 asm.fasta
amplicover array -o output.bed k-dist.tsv asm.fasta
```

#### 3. Palindromic arrays
```bash
samtools faidx asm.fasta
amplicover palarr-db -d asm.meryl -p asm -t 4 -m 20 asm.fasta
amplicover palarr -R chrY:1000000-3000000 -p region1 -t 4 -o palarr_out asm.fasta asm.kdistF.smooth.bedGraph asm.kdistR.smooth.bedGraph
```


## Input

- A single-chromosome genome assembly in FASTA format (repeat masking not required)
- A comparison chromosome FASTA for region classification
- K-mer distance TSV from `array-db` for tandem-array identification
- Indexed chromosome FASTA and smoothed F/R bedGraphs from `palarr-db` for palindromic-array identification

## Output

### Region classification

- `<target>.class.bed`: final sequence-class annotation for viewing in IGV
- `<target>.shared_vs_single_copy_kmer_fraction.pdf`: classification plot
- `<target>.shared_vs_sqrt_single_copy_kmer_fraction.pdf`: classification plot with a square-root-transformed single-copy k-mer fraction

`<target>` is derived from the target FASTA basename. Files are written to the directory specified by `-o`.

### Tandem arrays

BED format with two record types:

- **Array records** (`a1`, `a2`, ...): identified sequence arrays with summary statistics (length, unit count, mean unit length, mean k-mer distance (Q1-Q3), mode k-mer distance, proportion of mode k-mer distance)
- **Unit records** (`a2.u1`, `a2.u2`, ...): individual units within each array with alignment metrics (coverage, sequence identity, alignment length, query length, effective query length - trimmed when estimated query exceeds array boundary)

### Palindromic arrays

- `<prefix>_grouped_dedup.bed`: deduplicated arm groups
- `<prefix>_grouped.bedpe`: paired-arm coordinates
- `<prefix>_lineage/`: arm sequences, block decomposition and lineage results
- `<prefix>_sweep/`: cluster mapping and coverage results
- `<prefix>_cluster_evaluation.png`: cluster evaluation plot

`<prefix>` is set by `-p`. Files are written to the directory specified by `-o`; later outputs are not generated if no array is found at the lineage or clustering stage.



## Citation

If you reference Amplicover, please cite:

> Github repository: https://github.com/makovalab-psu/amplicover
>
> Zenodo DOI: [10.5281/zenodo.19516839](https://doi.org/10.5281/zenodo.19516839)



## License
All rights reserved. This software is provided for reference only. Redistribution or modification is not permitted without prior written consent from the authors.



## Contact
byungjune.ko@gmail.com


