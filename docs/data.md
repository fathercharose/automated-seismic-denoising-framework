# Data Policy

This repository is designed for use with public seismic datasets. The full datasets used in the manuscript are not bundled directly into the repository when their size is unsuitable for GitHub.

## Public datasets used in the study

- Stratton 3D
- F3 block
- CIG-Bench synthetic data

## What is included here

- Small sample `.npy` files under `data/sample_data/`
- Code paths that operate on public `.npy` seismic sections and volumes
- Documentation describing how to point the scripts to external public datasets

## What is not included

- Large full-size dataset copies when they exceed practical GitHub limits
- Any enterprise or non-public project files
- Any machine-specific absolute paths

## Expected data shape conventions

- 2-D sections: `[num_samples, num_traces]`
- 3-D volumes: `[time_or_depth, inline, crossline]`
