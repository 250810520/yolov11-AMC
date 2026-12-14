"""Run reproducible smoke, Stage 1, and Stage 2 training for YOLO11 AIFI-CARAFE-MCA."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PRETRAINED_WEIGHTS = ROOT / "AIFI-CARAFE-MCA-best.pt"
DATA_YAML = ROOT / "lv_yolo11.yaml"
PROJECT_DIR = ROOT / "runs/detect"

STAGE1_NAME = "gaijin_aifi_carafe_mca_stage1_20260925"
STAGE2_NAME = "gaijin_aifi_carafe_mca_stage2_20260925"
SMOKE_NAME = "gaijin_aifi_carafe_mca_smoke_20260925"
STAGE1_MAP50_WEIGHTS = PROJECT_DIR / STAGE1_NAME / "weights/best_map50.pt"


class Map50Checkpoint:
    """Save the latest checkpoint whenever validation mAP50 strictly improves."""

    def __init__(self):
        self.best = -math.inf

    def __call__(self, trainer):
        map50 = float(trainer.metrics["metrics/mAP50(B)"])
        if not math.isfinite(map50) or map50 <= self.best:
            return

        shutil.copy2(trainer.last, trainer.wdir / "best_map50.pt")
        metadata = {"epoch": int(trainer.epoch), "map50": map50}
        (trainer.save_dir / "best_map50.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self.best = map50


def build_model(weights: Path = PRETRAINED_WEIGHTS) -> YOLO:
    """Build the complete improved model directly from a training checkpoint."""
    return YOLO(weights, task="detect")


def build_train_kwargs(stage: str, epochs: int | None = None, fraction: float | None = None) -> dict:
    """Build the exact Ultralytics training arguments for a requested stage."""
    common = {
        "data": DATA_YAML,
        "imgsz": 576,
        "batch": 8,
        "device": 0,
        "workers": 0,
        "optimizer": "AdamW",
        "weight_decay": 0.0005,
        "mixup": 0,
        "copy_paste": 0,
        "hsv_h": 0,
        "hsv_s": 0.1,
        "hsv_v": 0.2,
        "degrees": 0,
        "translate": 0.05,
        "scale": 0.2,
        "shear": 0,
        "perspective": 0,
        "flipud": 0,
        "fliplr": 0.5,
        "amp": True,
        "cache": False,
        "seed": 0,
        "deterministic": True,
        "pretrained": True,
        "save": True,
        "save_period": -1,
        "val": True,
        "plots": True,
        "project": PROJECT_DIR,
    }
    stages = {
        "stage1": {
            "name": STAGE1_NAME,
            "exist_ok": False,
            "epochs": 80,
            "patience": 40,
            "lr0": 0.0002,
            "lrf": 0.05,
            "cos_lr": True,
            "warmup_epochs": 3,
            "mosaic": 0.3,
            "close_mosaic": 15,
            "fraction": 1.0,
        },
        "stage2": {
            "name": STAGE2_NAME,
            "exist_ok": False,
            "epochs": 30,
            "patience": 30,
            "lr0": 0.00005,
            "lrf": 0.1,
            "cos_lr": True,
            "warmup_epochs": 0,
            "mosaic": 0,
            "close_mosaic": 0,
            "fraction": 1.0,
        },
        "smoke": {
            "name": SMOKE_NAME,
            "exist_ok": True,
            "epochs": 1,
            "patience": 1,
            "lr0": 0.0002,
            "lrf": 0.05,
            "cos_lr": True,
            "warmup_epochs": 3,
            "mosaic": 0,
            "close_mosaic": 0,
            "fraction": 0.05,
            "plots": False,
        },
    }
    if stage not in stages:
        raise ValueError(f"unknown stage {stage!r}; expected one of: smoke, stage1, stage2")

    kwargs = {**common, **stages[stage]}
    if epochs is not None:
        kwargs["epochs"] = epochs
    if fraction is not None:
        kwargs["fraction"] = fraction
    return kwargs


def train(stage: str, epochs: int | None = None, fraction: float | None = None):
    """Train one reproducible stage after validating its inputs and output location."""
    kwargs = build_train_kwargs(stage, epochs=epochs, fraction=fraction)
    source = STAGE1_MAP50_WEIGHTS if stage == "stage2" else PRETRAINED_WEIGHTS

    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"required dataset configuration is missing: {DATA_YAML}")
    if not source.is_file():
        raise FileNotFoundError(f"required {stage} model source is missing: {source}")

    output_dir = Path(kwargs["project"]) / kwargs["name"]
    if not kwargs["exist_ok"] and output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing {stage} output directory: {output_dir}")

    model = build_model(source)
    model.add_callback("on_model_save", Map50Checkpoint())
    return model.train(**kwargs)


def parse_args():
    """Parse command-line controls for a reproducible training stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("smoke", "stage1", "stage2"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.stage, epochs=args.epochs, fraction=args.fraction)
