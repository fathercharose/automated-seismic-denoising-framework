# Automated Seismic Denoising Framework

This repository contains the public research code for an automated deep learning framework for the joint attenuation of random noise and erratic noise in seismic data. The repository is organized for manuscript support and reviewer-friendly reproducibility, with both notebook-based and command-line prediction entry points, the final published MUnet checkpoint, and the core AutoML training components.

## Repository Structure

- `src/seismic_automl/`
  Core Python package containing model definitions, inference utilities, dataset loading, and the AutoML training modules.
- `scripts/`
  Command-line entry points for prediction and stage-wise AutoML execution.
- `notebooks/`
  Jupyter notebooks for reviewer-friendly interactive reproduction.
- `models/`
  Published model weights and model notes.
- `configs/`
  Sanitized checkpoint metadata and runtime configuration files.
- `data/sample_data/`
  Small example `.npy` files for smoke testing and repository demonstration.
- `docs/`
  Data-policy and reproducibility notes.
- `outputs/`
  Example outputs and default local run destinations.

## Main Reproduction Paths

### 1. Quick prediction on 2-D `.npy` sections

Install the package and run:

```bash
pip install -e .
python scripts/predict_sections.py --input-dir data/sample_data/noisy_sections --clean-dir data/sample_data/clean_sections
```

This uses the included `stage_4_exp_4_checkpoint.pth` checkpoint and writes denoised outputs plus a JSON summary under `outputs/prediction_results/`.

### 2. Interactive notebook reproduction

Open:

```text
notebooks/predict_patch_one.ipynb
```

The notebook is intended for reviewers and readers who prefer an interactive workflow.

### 3. AutoML training workflow

The AutoML training code is preserved in:

```text
src/seismic_automl/automl/
```

The wrapper script is:

```bash
python scripts/run_automl_stage.py --stage 4 --resume
```

Training outputs default to the repository-local directory:

```text
outputs/automl/
```

## Model Checkpoint

The main published checkpoint is:

```text
models/stage_4_exp_4_checkpoint.pth
```

Its matching sanitized metadata file is:

```text
configs/stage_4_exp_4_checkpoint_metadata.json
```

This checkpoint corresponds to the final MUnet configuration used as the primary model in the manuscript.

## Data Notes

The study uses public seismic datasets, but full dataset copies are not bundled into the repository when their size is unsuitable for GitHub. Small sample data are included for smoke testing. See [docs/data.md](docs/data.md) for details.

## Public-Release Notes

- Personal absolute paths have been removed from the public inference workflow.
- Enterprise project files are not included.
- Third-party comparison methods are intentionally excluded from the core public release scope of this repository.
- The repository focuses on the authors' own method and the assets required to reproduce it.

## Citation

If you use this code or the checkpoint in academic work, please cite the associated manuscript and update `CITATION.cff` with the final bibliographic metadata before public release.

## License

This repository still requires a final user-selected open-source license before public GitHub release.
