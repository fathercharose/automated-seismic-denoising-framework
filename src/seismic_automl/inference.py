from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .models import MSDAF_dropout_model as msdaf_module
from .project_paths import DEFAULT_CONFIGS_DIR, DEFAULT_MODELS_DIR
from .utils.tools_functions import yc_patch, yc_patch_inv


def _require_torch():
    import torch
    import torch.nn as nn

    return torch, nn


def calculate_snr(clean: np.ndarray, denoised: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float32)
    denoised = np.asarray(denoised, dtype=np.float32)
    noise_power = np.mean(np.square(clean - denoised))
    if noise_power == 0:
        return float("inf")
    signal_power = np.mean(np.square(clean))
    return float(10 * np.log10(signal_power / noise_power))


def _get_device(device: str | Any | None = None):
    torch, _ = _require_torch()
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _build_module_ablation_unet_class():
    torch, nn = _require_torch()

    class ResidualConvBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dropout_rate: float):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout_rate),
            )
            self.shortcut = (
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
                if in_channels != out_channels
                else nn.Identity()
            )

        def forward(self, x):
            return self.conv(x) + self.shortcut(x)

    class ModuleAblationUNet(nn.Module):
        """Stage-4 module-ablation U-Net consistent with the published checkpoint."""

        def __init__(
            self,
            input_channels: int = 1,
            output_channels: int = 1,
            encode_dropout_rate: float = 0.1,
            decode_dropout_rate: float = 0.1,
            use_downsample: bool = False,
            use_upsample: bool = False,
            use_cbam: bool = False,
            use_multiscale: bool = False,
            use_soft_threshold: bool = False,
        ):
            super().__init__()

            self.use_downsample = use_downsample
            self.use_upsample = use_upsample
            base_channels = [64, 128, 256, 512]

            self.enc1 = self._build_conv_block(input_channels, base_channels[0], encode_dropout_rate)
            self.enc2 = self._build_conv_block(base_channels[0], base_channels[1], encode_dropout_rate)
            self.enc3 = self._build_conv_block(base_channels[1], base_channels[2], encode_dropout_rate)
            self.bottleneck = self._build_conv_block(base_channels[2], base_channels[3], encode_dropout_rate)

            if self.use_upsample:
                dec3_in = base_channels[2] * 2
                dec2_in = base_channels[1] * 2
                dec1_in = base_channels[0] * 2
            else:
                dec3_in = base_channels[2] * 3
                dec2_in = base_channels[1] * 3
                dec1_in = base_channels[0] * 3

            self.dec3 = self._build_conv_block(dec3_in, base_channels[2], decode_dropout_rate)
            self.dec2 = self._build_conv_block(dec2_in, base_channels[1], decode_dropout_rate)
            self.dec1 = self._build_conv_block(dec1_in, base_channels[0], decode_dropout_rate)

            self.pool = nn.MaxPool2d(2, 2)
            self.down1 = msdaf_module.DownSample(base_channels[0])
            self.down2 = msdaf_module.DownSample(base_channels[1])
            self.down3 = msdaf_module.DownSample(base_channels[2])

            self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.up1 = msdaf_module.UpSample(base_channels[3], base_channels[2], decode_dropout_rate)
            self.up2 = msdaf_module.UpSample(base_channels[2], base_channels[1], decode_dropout_rate)
            self.up3 = msdaf_module.UpSample(base_channels[1], base_channels[0], decode_dropout_rate)

            self.post_layers = nn.ModuleDict(
                {
                    "enc1": self._build_post_layers(base_channels[0], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    "enc2": self._build_post_layers(base_channels[1], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    "enc3": self._build_post_layers(base_channels[2], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    "bottleneck": self._build_post_layers(base_channels[3], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    "dec3": self._build_post_layers(base_channels[2], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    "dec2": self._build_post_layers(base_channels[1], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                    "dec1": self._build_post_layers(base_channels[0], decode_dropout_rate, use_cbam, use_multiscale, use_soft_threshold),
                }
            )
            self.final = nn.Conv2d(base_channels[0], output_channels, kernel_size=1, stride=1, padding=0, bias=True)

        def _build_conv_block(self, in_channels: int, out_channels: int, dropout_rate: float):
            return ResidualConvBlock(in_channels, out_channels, dropout_rate)

        def _build_post_layers(
            self,
            channels: int,
            dropout_rate: float,
            use_cbam: bool,
            use_multiscale: bool,
            use_soft_threshold: bool,
        ):
            layers = []
            if use_cbam:
                layers.append(msdaf_module.CBAM(channels))
            if use_multiscale:
                layers.append(msdaf_module.MultiScaleConv(channels, channels, dropout_rate))
            if use_soft_threshold:
                layers.append(msdaf_module.SoftThreshold(channels))
            return nn.Sequential(*layers) if layers else nn.Identity()

        def _post(self, name: str, tensor):
            return self.post_layers[name](tensor)

        def forward(self, x):
            enc1 = self._post("enc1", self.enc1(x))
            enc2_in = self.pool(self.down1(enc1)) if self.use_downsample else self.pool(enc1)
            enc2 = self._post("enc2", self.enc2(enc2_in))
            enc3_in = self.pool(self.down2(enc2)) if self.use_downsample else self.pool(enc2)
            enc3 = self._post("enc3", self.enc3(enc3_in))
            bn_in = self.pool(self.down3(enc3)) if self.use_downsample else self.pool(enc3)
            bottleneck = self._post("bottleneck", self.bottleneck(bn_in))

            dec3_up = self.up1(bottleneck) if self.use_upsample else self.upsample(bottleneck)
            dec3 = self._post("dec3", self.dec3(torch.cat([dec3_up, enc3], dim=1)))
            dec2_up = self.up2(dec3) if self.use_upsample else self.upsample(dec3)
            dec2 = self._post("dec2", self.dec2(torch.cat([dec2_up, enc2], dim=1)))
            dec1_up = self.up3(dec2) if self.use_upsample else self.upsample(dec2)
            dec1 = self._post("dec1", self.dec1(torch.cat([dec1_up, enc1], dim=1)))
            return self.final(dec1)

    return ModuleAblationUNet


def load_munet_model(
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str | Any | None = None,
):
    torch, _ = _require_torch()
    device = _get_device(device)
    checkpoint_path = Path(checkpoint_path or (DEFAULT_MODELS_DIR / "stage_4_exp_4_checkpoint.pth")).resolve()
    config_path = Path(config_path or (DEFAULT_CONFIGS_DIR / "stage_4_exp_4_checkpoint_metadata.json")).resolve()

    with config_path.open("r", encoding="utf-8") as file:
        checkpoint_metadata = json.load(file)

    config = checkpoint_metadata.get("config", checkpoint_metadata)
    flags = config.get("module_ablation_flags", {}) or {}
    ModuleAblationUNet = _build_module_ablation_unet_class()
    model = ModuleAblationUNet(
        input_channels=1,
        output_channels=1,
        encode_dropout_rate=config.get("encode_dropout_rate", 0.1),
        decode_dropout_rate=config.get("decode_dropout_rate", 0.1),
        use_downsample=bool(flags.get("use_downsample", False)),
        use_upsample=bool(flags.get("use_upsample", False)),
        use_cbam=bool(flags.get("use_cbam", False)),
        use_multiscale=bool(flags.get("use_multiscale", False)),
        use_soft_threshold=bool(flags.get("use_soft_threshold", False)),
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    cleaned_state_dict = {}
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key.startswith("total_") or ".total_" in clean_key:
            continue
        cleaned_state_dict[clean_key] = value

    model.load_state_dict(cleaned_state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, config


def predict_with_sliding_window(
    model,
    data_2d: np.ndarray,
    patch_size: int = 224,
    stride: int | None = None,
    device: str | Any | None = None,
    batch_size: int = 16,
) -> np.ndarray:
    torch, _ = _require_torch()
    device = _get_device(device)
    stride = int(stride if stride is not None else int(patch_size * 0.75))
    data_2d = np.asarray(data_2d, dtype=np.float32)
    if data_2d.ndim != 2:
        raise ValueError(f"predict_with_sliding_window expects a 2D array, got shape {data_2d.shape}")

    patch_vectors = yc_patch(data_2d, patch_size, patch_size, stride, stride)
    if patch_vectors.size == 0:
        raise ValueError("No patches were generated from the input data.")

    num_patches = patch_vectors.shape[0]
    patch_tensor = torch.from_numpy(patch_vectors.reshape(num_patches, 1, patch_size, patch_size)).float().to(device)

    predictions = []
    with torch.no_grad():
        for start in range(0, num_patches, batch_size):
            batch = patch_tensor[start : start + batch_size]
            pred = model(batch)
            predictions.append(pred.detach().cpu().numpy())

    pred_array = np.concatenate(predictions, axis=0)
    pred_flat = pred_array.reshape(num_patches, -1)
    reconstructed = yc_patch_inv(pred_flat.T, data_2d.shape[0], data_2d.shape[1], patch_size, patch_size, stride, stride)
    return np.asarray(reconstructed, dtype=np.float32)


def predict_pipeline(
    data_2d: np.ndarray,
    model,
    patch_size: int = 224,
    stride: int | None = None,
    device: str | Any | None = None,
    batch_size: int = 16,
):
    original = np.asarray(data_2d, dtype=np.float32)
    scale = float(np.max(np.abs(original)))
    if scale < 1e-12:
        scale = 1.0

    normalized = original / scale
    denoised_norm = predict_with_sliding_window(
        model=model,
        data_2d=normalized,
        patch_size=patch_size,
        stride=stride,
        device=device,
        batch_size=batch_size,
    )
    denoised = denoised_norm * scale
    residual = original - denoised
    stats = {
        "scale": scale,
        "normalized_max_abs": float(np.max(np.abs(denoised_norm))),
        "normalized_mean": float(np.mean(denoised_norm)),
        "normalized_std": float(np.std(denoised_norm)),
    }
    return denoised.astype(np.float32), residual.astype(np.float32), stats


def create_infer_fn(
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str | Any | None = None,
    patch_size: int = 224,
    stride: int | None = None,
    batch_size: int = 16,
) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]], dict[str, Any]]:
    model, model_config = load_munet_model(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        device=device,
    )
    runtime_config = {
        "method_name": "MUnet",
        "checkpoint_path": str(Path(checkpoint_path or (DEFAULT_MODELS_DIR / "stage_4_exp_4_checkpoint.pth")).resolve()),
        "config_path": str(Path(config_path or (DEFAULT_CONFIGS_DIR / "stage_4_exp_4_checkpoint_metadata.json")).resolve()),
        "patch_size": int(patch_size),
        "stride": int(stride if stride is not None else int(patch_size * 0.75)),
        "batch_size": int(batch_size),
        "device": str(_get_device(device)),
        "model_config": model_config,
    }

    def infer_fn(noisy_data: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        denoised, residual, stats = predict_pipeline(
            data_2d=noisy_data,
            model=model,
            patch_size=runtime_config["patch_size"],
            stride=runtime_config["stride"],
            device=runtime_config["device"],
            batch_size=runtime_config["batch_size"],
        )
        return denoised, {
            "residual_std": float(np.std(residual)),
            **stats,
        }

    return infer_fn, runtime_config


def _coerce_clean_reference(raw_noise_free_data: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(raw_noise_free_data, np.ndarray):
        return raw_noise_free_data.astype(np.float32)
    return np.load(Path(raw_noise_free_data)).astype(np.float32)


def _resolve_clean_reference_for_file(
    noisy_file_path: Path,
    raw_noise_free_data: str | Path | np.ndarray | None = None,
    raw_noise_free_data_dir: str | Path | None = None,
) -> tuple[np.ndarray | None, str | None]:
    if raw_noise_free_data_dir is not None:
        clean_path = Path(raw_noise_free_data_dir) / noisy_file_path.name
        if not clean_path.exists():
            raise FileNotFoundError(
                f"Cannot find the clean reference file matching {noisy_file_path.name} in {raw_noise_free_data_dir}"
            )
        return np.load(clean_path).astype(np.float32), str(clean_path)

    if raw_noise_free_data is None:
        return None, None

    clean_reference = _coerce_clean_reference(raw_noise_free_data)
    clean_reference_path = str(raw_noise_free_data) if not isinstance(raw_noise_free_data, np.ndarray) else "<in-memory-array>"
    return clean_reference, clean_reference_path


def process_npy_directory(
    input_data_dir: str | Path,
    processed_data_save_dir: str | Path,
    processed_time_snr_record_path: str | Path,
    infer_fn: Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]],
    raw_noise_free_data: str | Path | np.ndarray | None = None,
    raw_noise_free_data_dir: str | Path | None = None,
    method_name: str | None = "MUnet",
) -> dict[str, Any]:
    input_data_dir = Path(input_data_dir)
    processed_data_save_dir = Path(processed_data_save_dir)
    processed_time_snr_record_path = Path(processed_time_snr_record_path)

    processed_data_save_dir.mkdir(parents=True, exist_ok=True)
    processed_time_snr_record_path.parent.mkdir(parents=True, exist_ok=True)

    npy_files = sorted(path for path in input_data_dir.glob("*.npy") if path.is_file())
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {input_data_dir}")

    records: list[dict[str, Any]] = []
    total_processing_time = 0.0

    for npy_path in npy_files:
        noisy_data = np.load(npy_path).astype(np.float32)
        clean_reference, clean_reference_path = _resolve_clean_reference_for_file(
            noisy_file_path=npy_path,
            raw_noise_free_data=raw_noise_free_data,
            raw_noise_free_data_dir=raw_noise_free_data_dir,
        )
        start = time.perf_counter()
        denoised_data, infer_meta = infer_fn(noisy_data)
        elapsed = time.perf_counter() - start
        total_processing_time += elapsed

        output_path = processed_data_save_dir / npy_path.name
        np.save(output_path, denoised_data.astype(np.float32))

        snr_before = None
        snr_after = None
        if clean_reference is not None:
            snr_before = calculate_snr(clean_reference, noisy_data)
            snr_after = calculate_snr(clean_reference, denoised_data)

        records.append(
            {
                "file_name": npy_path.name,
                "input_path": str(npy_path),
                "clean_reference_path": clean_reference_path,
                "output_path": str(output_path),
                "processing_time_seconds": float(elapsed),
                "snr_before_db": snr_before,
                "snr_after_db": snr_after,
                "infer_meta": infer_meta,
            }
        )

    summary = {
        "method_name": method_name,
        "input_data_dir": str(input_data_dir),
        "raw_noise_free_data_path": (
            str(raw_noise_free_data)
            if raw_noise_free_data is not None and not isinstance(raw_noise_free_data, np.ndarray)
            else None
        ),
        "raw_noise_free_data_dir": str(raw_noise_free_data_dir) if raw_noise_free_data_dir is not None else None,
        "processed_data_save_dir": str(processed_data_save_dir),
        "processed_time_snr_record_path": str(processed_time_snr_record_path),
        "num_files": len(records),
        "average_processing_time_seconds": float(total_processing_time / len(records)),
        "records": records,
    }
    processed_time_snr_record_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
