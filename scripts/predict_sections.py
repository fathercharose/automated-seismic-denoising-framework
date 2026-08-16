from __future__ import annotations

import argparse
import json
from pathlib import Path

from seismic_automl.inference import create_infer_fn, process_npy_directory
from seismic_automl.project_paths import DEFAULT_CONFIGS_DIR, DEFAULT_MODELS_DIR, DEFAULT_NOTEBOOK_OUTPUT_DIR


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MUnet denoising on a directory of 2-D seismic sections stored as .npy files."
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing noisy .npy sections.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_NOTEBOOK_OUTPUT_DIR / "denoised_sections"),
        help="Directory to save denoised .npy outputs.",
    )
    parser.add_argument(
        "--record-path",
        default=str(DEFAULT_NOTEBOOK_OUTPUT_DIR / "prediction_summary.json"),
        help="JSON file used to store runtime and SNR records.",
    )
    parser.add_argument(
        "--clean-dir",
        default=None,
        help="Optional directory containing clean references with matching file names.",
    )
    parser.add_argument(
        "--clean-file",
        default=None,
        help="Optional single clean reference .npy file shared by all noisy inputs.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=str(DEFAULT_MODELS_DIR / "stage_4_exp_4_checkpoint.pth"),
        help="Checkpoint path for the published MUnet model.",
    )
    parser.add_argument(
        "--config-path",
        default=str(DEFAULT_CONFIGS_DIR / "stage_4_exp_4_checkpoint_metadata.json"),
        help="Sanitized checkpoint metadata path.",
    )
    parser.add_argument("--patch-size", type=int, default=224, help="Sliding-window patch size.")
    parser.add_argument("--stride", type=int, default=None, help="Sliding-window stride. Defaults to 75% of patch size.")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--device", default=None, help="Force a torch device string such as cpu or cuda.")
    return parser.parse_args()


def main():
    args = parse_args()

    infer_fn, runtime_config = create_infer_fn(
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        device=args.device,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
    )

    raw_noise_free_data = args.clean_file
    raw_noise_free_data_dir = args.clean_dir
    if raw_noise_free_data is None and raw_noise_free_data_dir is None:
        print("No clean reference was supplied. Denoised outputs and runtime records will still be generated, but SNR fields will remain null.")

    summary = process_npy_directory(
        input_data_dir=args.input_dir,
        processed_data_save_dir=args.output_dir,
        processed_time_snr_record_path=args.record_path,
        infer_fn=infer_fn,
        raw_noise_free_data=raw_noise_free_data,
        raw_noise_free_data_dir=raw_noise_free_data_dir,
        method_name="MUnet",
    )

    print(json.dumps({"status": "ok", "num_files": summary["num_files"], "record_path": summary["processed_time_snr_record_path"]}, indent=2))


if __name__ == "__main__":
    main()
