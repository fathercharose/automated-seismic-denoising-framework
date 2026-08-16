# Reproducibility Notes

## Main reproduction path

1. Install the Python dependencies from `requirements.txt`.
2. Use the published checkpoint in `models/`.
3. Run `scripts/predict_sections.py` on a directory of `.npy` seismic sections.
4. Optionally provide clean references to obtain SNR-based records.

## Training path

The AutoML training code is preserved under `src/seismic_automl/automl/`. It has been refactored to write outputs into the repository-local `outputs/automl/` directory by default. Training still requires public dataset locations to be supplied through the configuration you provide at runtime.

## Public-release hygiene

- Private absolute paths have been removed from the public inference entry points and checkpoint metadata.
- The repository includes the final checkpoint used for the manuscript’s main model.
- Large full datasets should be obtained separately and referenced through local paths on the user’s machine.
