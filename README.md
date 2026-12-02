# Leaf2Loci

Leaf2Loci integrates AI-based disease phenotyping with genome-wide association studies (GWAS) and accompanies the manuscript **AI-derived and visual Ramularia leaf spot severity share GWAS signals despite weak phenotypic correlation**.

The workflow compares AI-derived and conventional visual assessments of Ramularia leaf spot severity in barley using 175 recombinant inbred lines (RILs) from two connected F6 populations and 15,919 SNPs mapped to Morex V3. It includes phenotype and genotype preparation, mixed-model GWAS, association concordance, locus overlap, candidate-gene annotation and quantitative genetic analyses.

## Reproduction options

| Starting point | Mode | Description |
|---|---|---|
| Prepared phenotypes | `phenotypes --fast` | Recompute core GWAS analyses and regenerate publication outputs using archived GEMMA results. |
| Prepared phenotypes | `phenotypes` | Recompute all downstream analyses, including GEMMA. |
| Stitched predictions | `stitched` | Recalculate leaf-level severity from RGB images and segmentation masks, then run all analyses. |
| Image patches | `patches` | Run segmentation inference, reconstruct leaves, extract severity and run all analyses. |

## Installation and data

Install Docker with Docker Compose V2 (Linux/AMD64 container environment), then run:

```bash
git clone https://github.com/grimmlab/Leaf2Loci.git
cd Leaf2Loci
docker compose build
```

The Dockerfile installs Python 3.10, PyTorch 1.11.0+cu113, PLINK 1.90b6.16, GEMMA 0.98.5 and a pinned revision of permGWAS2, together with the analysis dependencies.

Download the following resources and preserve the specified paths:

| Resource | Required for | Destination after extraction |
|---|---|---|
| `Supplementary_Data_S7_Genotype_data.zip` (manuscript supplementary data) | All modes | `data/genotypes/Genotype_data.xlsx` |
| [`Hv_Morex.pgsb.Jul2020.gff3`](https://doi.ipk-gatersleben.de/DOI/b2f47dfb-47ff-4114-89ae-bad8dcc515a1/5d16cc17-c37f-417f-855d-c5e72c721f6c/1) (IPK) | All modes | `data/annotation/Hv_Morex.pgsb.Jul2020.gff3` |
| `images.zip` ([Mendeley Data](https://doi.org/10.17632/sm74jynp22.1)) | `stitched`, `patches` | `data/images/` |
| `BarleyDiseaseSegmentation.zip` ([Mendeley Data](https://doi.org/10.17632/sm74jynp22.1)) | `patches` | `external/BarleyDiseaseSegmentation/` |

The genotype workbook contains 175 RILs and three parental reference samples. Prepared phenotypes, SNP positions, curated annotation resources and precomputed GEMMA outputs are included in this repository. The large GFF3 file is obtained directly from its original source. Neither Mendeley archive is needed for phenotype-based reproduction.

## Usage

Run all commands from the repository root.

### Quick start (recommended)

```bash
docker compose run --rm leaf2loci python3 run_pipeline.py --mode phenotypes --fast
```

The fast option recomputes Steps 01–12b, reuses published GEMMA outputs (Steps 13–14d) and regenerates all manuscript figures, tables and supplementary exports. Use only the original publication genotype and phenotype inputs. This option is not an independent recomputation of the quantitative genetic estimates.

### Full reproduction

From prepared phenotypes:

```bash
docker compose run --rm leaf2loci python3 run_pipeline.py --mode phenotypes
```

From stitched RGB images and prediction masks:

```bash
docker compose run --rm leaf2loci python3 run_pipeline.py --mode stitched
```

From preprocessed image patches (requires the external segmentation package and its Python dependencies):

```bash
docker compose -f docker-compose.yml -f docker-compose.segmentation.yml run --rm leaf2loci python3 run_pipeline.py --mode patches
```

For NVIDIA GPU execution, add `-f docker-compose.gpu.yml` before `run`. A compatible NVIDIA driver and NVIDIA Container Toolkit are required. The segmentation override mounts the external package; any additional inference dependencies must be installed in the execution environment before running patch-based reproduction.

The full workflow is computationally intensive, particularly the GEMMA jackknife and bootstrap analyses. Image-based modes recalculate disease severity, including the training-leaf reflection-padding correction. Regenerated inference results may vary across computational environments.

### Execution controls

Append `--dry-run` to check inputs and configuration, `--until-step 12b` to stop after candidate-gene prioritisation, or `--resume` to continue an existing execution with unchanged inputs and options. Move the existing mode-specific output directory aside before starting a fresh run or switching between fast and full execution.

## Repository structure and outputs

```text
Leaf2Loci/
├── data/                 # Research inputs and annotation resources
├── docker/               # Dependency and environment locks
├── external/             # Segmentation package (download separately)
├── scripts/              # Phenotyping, analysis, figures and publication exports
├── results/              # Archived GEMMA outputs and generated results
├── config.yaml           # Analysis parameters and paths
├── Dockerfile
├── docker-compose*.yml
└── run_pipeline.py
```

Each execution writes to `results/reproduction/<mode>/`, including intermediate results, logs, a configuration snapshot and an execution manifest.

Publication outputs are generated in the following subdirectories:

- `15_figures/`: six manuscript and supplementary figures.
- `publication/tables/`: 23 manuscript and supplementary tables.
- `16_supplementary/`: five supplementary data exports.

The archived GEMMA files under `results/13_snp_heritability/` and `results/14_genetic_correlation/` are retained unchanged.

## External resources and references

- **Genomic resources:** barley 50K iSelect SNP array ([Bayer et al., 2017](https://doi.org/10.3389/fpls.2017.01792)) and Morex V3 reference genome ([Mascher et al., 2021](https://doi.org/10.1093/plcell/koab077)). The SNP-position workbook [`SNPPositions_50k_on_MorexV3.xlsx`](https://ics.hutton.ac.uk/50k/resources/SNPPositions_50k_on_MorexV3.xlsx) was obtained from the [James Hutton Institute Barley 50K SNP Platform](https://ics.hutton.ac.uk/50k/index.pl). Structural gene annotation is available from the [IPK Morex V3 dataset](https://doi.org/10.5447/ipk/2021/3).

- **Literature resources:** `Leaf2Loci_Literature_Identifiers.xlsx` compiles identifiers from [Sjökvist et al. (2019)](https://doi.org/10.1094/MPMI-05-18-0113-R), [Lemcke et al. (2021)](https://doi.org/10.3389/fpls.2021.747661) and [Lemcke et al. (2024)](https://doi.org/10.3389/fpls.2024.1367271). `Leaf2Loci_Ramularia_Rulebook.xlsx` contains functional annotation and prioritisation criteria, with additional references documented in the workbook.

- **Software:** [permGWAS2](https://github.com/grimmlab/permGWAS), [PLINK](https://www.cog-genomics.org/plink/1.9/), [GEMMA](https://github.com/genetics-statistics/GEMMA) and [BarleyDiseaseSegmentation](https://github.com/grimmlab/BarleyDiseaseSegmentation).

## Citation

When using Leaf2Loci, please cite the accompanying manuscript, this repository and the image/model dataset as applicable: [Mendeley Data, DOI: 10.17632/sm74jynp22.1](https://doi.org/10.17632/sm74jynp22.1).

## License

The Leaf2Loci source code is released under the
[MIT License](LICENSE).

Research datasets and third-party resources remain
subject to their respective licensing terms.
