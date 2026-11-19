# T-ChIC H3K4me3 to GEX preparation

This route prepares H3K4me3 counts and unspliced RNA for the OpenProblems
modality prediction benchmark. It currently supports H3K4me3 only.

## Data preparation

The preparation workflow:
- Selects cells and genes using the filtered dataset and the existing plate split.
- Reads raw counts and adds cell annotations.
- Normalizes each modality with the official `log_cp` component: CP10k followed by log1p.
- Creates four benchmark files: `train_mod1.h5ad`, `train_mod2.h5ad`,
  `test_mod1.h5ad` and `test_mod2.h5ad`.

Modality 1 is H3K4me3; modality 2 is RNA. The `test` files contain validation
cells. Final-test cells are excluded. This workflow does not generate a split.

Annotations are matched by sample, mark and barcode. The fixed prefix
`PZ-MB-TChIC-` is removed from annotation sample IDs before matching.

## Build

Run from the repository root with the `thesis` environment active.
Viash 0.9.7, Nextflow and Apptainer must be available.

```bash
python scripts/build_tchic_prepare.py --target target_tchic_prepare
```

This builds the preparation components and processor container. It uses the datasets dependency pinned to commit `106edbdeae9775d71bdfb4e2dcca67e187dc843b`.
Build records are saved in `target_tchic_prepare/runtime/`.

The R and Python container files must already exist at the paths that are configured in `scripts/build_tchic_prepare.py`.
The recipe for that is at `src/data_processors/process_dataset/runtime.def`.

## Prepare data

Edit the settings and input paths at the top of `scripts/run_tchic_prepare.sh`.
Choose an unused `PREPARATION_NUMBER`, then run:

```bash
bash scripts/run_tchic_prepare.sh
```

The four files are saved under:
`outputs/tchic/prepared/<DATASET>/preparation_<PREPARATION_NUMBER>/published/`.

Container paths are set in `src/workflows/prepare_tchic/runtime.config`.
These paths refer to the current local installation.

## Checked execution

- 2026-11-05 - `preparation_001`: all 6 processes completed successfully.
- 2026-11-18 - `preparation_002`: all 6 processes completed successfully.

Preparation creates the four benchmark input files.

Earlier runs and checks are saved in
`outputs/tchic/runs/real_20261023_124600/verification/`.
