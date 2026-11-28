# HTGAT for Urban Pluvial Flood Susceptibility Assessment

This repository is the paper-aligned implementation and data release for **Topology-guided Graph Attention with Distinct Hydrological Relations for Urban Pluvial Flood Susceptibility Assessment**.

HTGAT combines eight grid-level node factors with four physically distinct graph relations: surface runoff, drainage conveyance, river routing and outfall exchange, and spatial adjacency. Each relation has an independent edge encoder and GATv2 branch. Availability-masked adaptive fusion combines only the relations present at each node, and a sigmoid output produces the flood susceptibility index (FSI).

The release supports two strict workflows:

1. leakage-controlled source-region training with fivefold spatial cross-validation and five paired repeats;
2. frozen external inference and evaluation in Tongzhou, with no external fine-tuning, threshold tuning, recalibration, or output-head optimization.

## Scientific scope

The implementation follows the manuscript rather than exploratory enhanced or regional-adaptation code. In particular:

- the source positive definition uses the 141 recorded locations and contains 3,942 positive grids before spatial-gap exclusion;
- published training samples contain only hard binary labels and are balanced 1:1;
- node and edge preprocessing is fitted on the source training partition only;
- graph edges crossing spatial partitions are removed;
- the operating threshold is selected on source tune data by maximum balanced accuracy;
- Tongzhou labels are opened only after frozen predictions have been generated;
- the primary spatial output is raw FSI, without optimized risk categories or post-processing.

See [the reproducibility protocol](docs/REPRODUCIBILITY.md) for the exact rules and explicit exclusions.

## Repository structure

```text
.
|-- configs/
|   `-- paper_htgat.yaml
|-- data/
|   |-- source/
|   |   |-- node_features.csv.gz
|   |   |-- evaluation/
|   |   |-- relations/
|   |   |-- samples/
|   |   `-- splits/
|   `-- external/
|       |-- node_features.csv.gz
|       |-- node_coordinates.csv.gz
|       |-- relations/
|       `-- evaluation/
|-- docs/
|-- models/
|-- utils/
|-- train.py
|-- external_inference.py
`-- verify_repository.py
```

All data files and filenames use an English release schema. Large tables are compressed so every tracked file is below GitHub's 25 MiB browser-upload limit.

Both study areas retain the original observed-point inventory and the complete set of mapped positive grids:

- `data/source/evaluation/observed_points_to_grid.csv`: 141 source-region waterlogging points, their projected coordinates, and containing grid IDs;
- `data/source/evaluation/mapped_positive_grids.csv.gz`: all 3,942 source positive grids mapped to the nearest recorded point within 125 m;
- `data/external/evaluation/observed_points_to_grid.csv`: 13 independent Tongzhou waterlogging points, their projected coordinates, and containing grid IDs;
- `data/external/evaluation/mapped_positive_grids.csv.gz`: all 3,108 Tongzhou positive grids mapped to the nearest independent point within 125 m.

The source mapping defines training labels. The Tongzhou mapping is evaluation-only and is never used to fit preprocessing, model parameters, checkpoints, thresholds, calibration, or the output layer.

## Environment

Python 3.9 and PyTorch 2.5.1 were used for the manuscript implementation.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA, install the PyTorch 2.5.1 build appropriate for the local CUDA runtime before installing the remaining packages. Follow the official PyTorch and PyTorch Geometric installation instructions for platform-specific wheels.

## Verify the release

Run the repository audit before training:

```bash
python verify_repository.py
```

The audit checks required files, schemas, source sample balance, the 3,942-grid positive universe, spatial split coverage, relation endpoints, external evaluation tables, and the absence of prohibited calibration or output-head optimization code.

## Train HTGAT

Preview all 25 jobs:

```bash
python train.py --dry-run
```

Run the complete paper protocol on a CUDA device:

```bash
python train.py --device cuda
```

For a single smoke-test job:

```bash
python train.py --device cuda --folds 0 --repeats 1 --max-jobs 1
```

Training outputs are written to `checkpoints/fold_<n>/repeat_<n>_seed_<n>/`. Each checkpoint stores the model state, source-training preprocessing statistics, source tune threshold, feature order, architecture specification, and run metadata.

## Run strict external inference

After all 25 source checkpoints are available:

```bash
python external_inference.py --device cuda
```

The command produces:

- one full-domain FSI table for each paired repeat;
- a five-repeat mean FSI table;
- fixed-threshold external classification metrics;
- point-level FSI, top-20 percent coverage, and local matched-background contrasts;
- a run manifest confirming that no external calibration or adaptation occurred.

The script must find all 25 source checkpoints. This requirement prevents partial or locally tuned checkpoint sets from being reported as the paper's external validation.

## Data and model details

The eight node factors are dominant land use, elevation, NDVI, P24max (`P24P` in the data tables), heavy-precipitation frequency, TPI, average building height, and pipe density. The model uses two 1D convolutional layers, a 256-dimensional node representation, three relation-specific graph-attention blocks, and a 16-dimensional final node representation before sigmoid prediction.

Continuous node attributes are median-imputed and robustly scaled. Continuous edge attributes are scaled separately by relation. Adjacency is expanded in both directions during loading; surface, drainage, and river relations retain their recorded directions.

Detailed schemas are provided in [DATA_SCHEMA.md](docs/DATA_SCHEMA.md).

## Reproducibility notes

Full fivefold-by-five-repeat training is GPU-intensive because each run performs message passing over a large spatial graph. The original experiments were run on a cloud instance with an NVIDIA RTX 4090 (25.2 GB reported GPU memory), 14 AMD EPYC 9354 CPU cores, 60.1 GB system memory, and at least 400 GB of storage. Comparable CUDA hardware is recommended for the unchanged 256-dimensional paper model. The code also supports CPU execution, but full training is expected to be substantially slower. Random seeds and deterministic cuDNN settings are fixed by the configuration.

Source test data are used once after checkpoint and threshold selection on the source tune partition. External labels are evaluation-only and do not affect features, scaling, model weights, checkpoint choice, thresholds, or FSI.

## Citation

Please cite the accompanying manuscript and use the metadata in `CITATION.cff` when referencing this repository.

## Original repository

The public project is hosted at [cxss0319/htgat-pluvial-flood-susceptibility](https://github.com/cxss0319/htgat-pluvial-flood-susceptibility).
