# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Run a paired five-seed comparison of the two LV detectors."""

from __future__ import annotations

import csv
import gc
import json
import os
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch

from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel, yaml_model_load

SOURCE = ROOT / "AIFI-CARAFE-MCA-best.pt"
DATA = ROOT / "lv_yolo11.yaml"
OUTPUT = ROOT / "runs/detect/semantic_five_seeds_b4"
SEEDS = tuple(range(5))
CONFIGS = {
    "baseline": ROOT / "yolo11-aifi-carafe-mca.yaml",
    "semantic": ROOT / "yolo11n-aifi-carafe-mca-semantic.yaml",
}
NAMES = {"baseline": "AIFI–CARAFE–MCA", "semantic": "AIFI–CARAFE–MCA + Semantic Controller"}
METRICS = ("Precision", "Recall", "mAP50", "mAP75", "mAP50-95")
TRAIN = {
    "data": str(DATA),
    "epochs": 30,
    "imgsz": 576,
    "batch": 4,
    "device": 0,
    "workers": 0,
    "optimizer": "AdamW",
    "lr0": 0.0002,
    "lrf": 0.05,
    "cos_lr": True,
    "warmup_epochs": 2,
    "weight_decay": 0.0005,
    "mosaic": 0.3,
    "close_mosaic": 5,
    "translate": 0.05,
    "scale": 0.2,
    "hsv_h": 0,
    "hsv_s": 0.1,
    "hsv_v": 0.2,
    "amp": True,
    "deterministic": True,
    "cache": False,
    "patience": 0,
    "fraction": 1.0,
    "plots": False,
}
TEST = {
    "data": str(DATA),
    "split": "test",
    "imgsz": TRAIN["imgsz"],
    "batch": TRAIN["batch"],
    "device": TRAIN["device"],
    "workers": TRAIN["workers"],
    "augment": False,
    "quantize": 32,
    "iou": 0.7,
    "conf": 0.001,
    "rect": True,
    "plots": False,
    "verbose": False,
}


class HostMemoryTrainer(DetectionTrainer):
    """Use pageable data-loader buffers on the local Windows training host."""

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        """Build the standard loader with pinning disabled."""
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        loader.pin_memory = False
        loader.reset()
        return loader


def write_json(path: Path, value) -> None:
    """Publish a complete JSON file atomically."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def initialize(config: Path, seed: int, target: Path) -> None:
    """Build from YAML and transfer the same trained detector into either architecture."""
    torch.manual_seed(seed)
    original = YOLO(SOURCE, task="detect").model
    cfg = yaml_model_load(config)
    cfg["scale"] = "n"
    model = DetectionModel(cfg, nc=len(original.names), verbose=False)
    model.names = original.names
    tensors = original.state_dict()
    if config == CONFIGS["baseline"]:
        model.load_state_dict(tensors)
    else:
        mapped = {}
        for key, tensor in tensors.items():
            prefix, layer, suffix = key.split(".", 2)
            index = int(layer)
            mapped[f"{prefix}.{index + int(index >= 10)}.{suffix}"] = tensor
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        new_params = {
            name for name in model.state_dict() if name.startswith("model.10.") or ".semantic." in name
        }
        if set(missing) != new_params or unexpected:
            raise RuntimeError(f"Semantic transfer mismatch: {missing=}, {unexpected=}")

    model.eval()
    original.eval()
    image = torch.rand(1, 3, 96, 128)
    with torch.inference_mode():
        torch.testing.assert_close(model(image)[0], original(image)[0], rtol=0, atol=0)
    temporary = target.with_suffix(".tmp")
    torch.save({"model": model}, temporary)
    temporary.replace(target)


def record_epoch(trainer) -> None:
    """Record the selected validation epoch alongside the native best checkpoint."""
    if trainer.fitness == trainer.best_fitness:
        write_json(
            trainer.save_dir / "best_validation.json",
            {
                "epoch": trainer.epoch + 1,
                "mAP50": float(trainer.metrics["metrics/mAP50(B)"]),
                "mAP50-95": float(trainer.metrics["metrics/mAP50-95(B)"]),
            },
        )
    print(
        f"{trainer.save_dir.name} epoch {trainer.epoch + 1}/{trainer.epochs} "
        f"val mAP50-95={trainer.metrics['metrics/mAP50-95(B)']:.5f}",
        flush=True,
    )


def fit(variant: str, seed: int, run: Path) -> Path:
    """Train or resume a single model, preserving its validation-selected checkpoint."""
    best = run / "weights/best.pt"
    last = run / "weights/last.pt"
    if last.is_file():
        model = YOLO(last, task="detect")
        if best.is_file() and model.ckpt["epoch"] in (-1, TRAIN["epochs"] - 1):
            return best
        model.add_callback("on_model_save", record_epoch)
        model.train(trainer=HostMemoryTrainer, resume=True, data=str(DATA), save_dir=str(run))
    else:
        initial = run / "initialized.pt"
        if not initial.is_file():
            initialize(CONFIGS[variant], seed, initial)
        model = YOLO(initial, task="detect")
        model.add_callback("on_model_save", record_epoch)
        model.train(
            trainer=HostMemoryTrainer, **TRAIN, seed=seed, project=str(OUTPUT), name=run.name, exist_ok=True
        )
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def evaluate(checkpoint: Path, split: str, expected_images: int) -> dict:
    """Measure one split with the common FP32, single-scale protocol."""
    images_seen = []

    def record_eval_size(validator):
        images_seen.append(validator.seen)

    model = YOLO(checkpoint, task="detect")
    model.add_callback("on_val_end", record_eval_size)
    config = dict(TEST, split=split)
    box = model.val(**config, project=str(checkpoint.parents[1]), name=split, exist_ok=True).box
    values = dict(zip(METRICS, map(float, (box.mp, box.mr, box.map50, box.map75, box.map))))
    valid_metrics = all(isfinite(value) and 0 <= value <= 1 for value in values.values())
    if images_seen != [expected_images] or len(box.ap_class_index) != 6 or not valid_metrics:
        raise RuntimeError(f"Unexpected {split} results for {checkpoint}: {images_seen=}, {values=}")
    return values


def run_one(variant: str, seed: int) -> dict:
    """Evaluate the best epoch on the test split and record the seed's actual metrics."""
    run = OUTPUT / f"{variant}_seed{seed}"
    run.mkdir(exist_ok=True)
    result_path = run / "test_metrics.json"
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))

    print(f"Starting {variant}, seed {seed}", flush=True)
    best = fit(variant, seed, run)
    with (run / "results.csv").open(newline="", encoding="utf-8") as handle:
        epoch_rows = list(csv.DictReader(handle))
    if [int(row["epoch"]) for row in epoch_rows] != list(range(1, TRAIN["epochs"] + 1)):
        raise RuntimeError(f"Incomplete epoch history in {run}")

    values = evaluate(best, "test", 180)
    result = {
        "model": variant,
        "seed": seed,
        "checkpoint": str(best.relative_to(OUTPUT)),
        "epochs": len(epoch_rows),
        "validation": json.loads((run / "best_validation.json").read_text(encoding="utf-8")),
        "test_images": 180,
        "test": values,
    }
    write_json(result_path, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def summarize(results: list[dict]) -> None:
    """Write separate validation and test tables with sample standard deviations."""
    description = [
        "# LV 五随机种子对照结果",
        "",
        "数值为均值 ± 样本标准差，单位为百分比。两组使用种子 0、1、2、3、4。",
        "每次从同一份原始预训练权重微调 30 轮，输入尺寸 576，批量 4。",
        "按训练过程中的验证集 mAP50–95 选权重。以下两张表均用该权重重新评估对应划分，采用 FP32 单尺度推理。",
        "",
    ]
    header = ("Model", "n", *METRICS)
    dimensions = (("val", 162, "验证集"), ("test", 180, "独立测试集"))
    summary = {}
    for split, size, label in dimensions:
        description.extend([
            f"## {label}（{size} 张图像）",
            "",
            "| " + " | ".join(header) + " |",
            "| --- | " + " | ".join(["---:"] * (len(header) - 1)) + " |",
        ])
        statistics = {}
        for variant, name in NAMES.items():
            runs = [result for result in results if result["model"] == variant]
            if sorted(result["seed"] for result in runs) != list(SEEDS):
                raise RuntimeError(f"Cannot summarize incomplete seeds for {variant}")
            variant_stats = {}
            for metric in METRICS:
                values = [run[split][metric] for run in runs]
                variant_stats[metric] = {"mean": mean(values), "sample_sd": stdev(values)}
            statistics[variant] = {"model": name, "n": len(runs), **variant_stats}
            cells = [f"{100 * value['mean']:.2f} ± {100 * value['sample_sd']:.2f}" for value in variant_stats.values()]
            description.append("| " + " | ".join([name, str(len(runs)), *cells]) + " |")
        description.append("")
        summary[split] = {"images": size, "models": statistics}

    report = OUTPUT / "five_seed_table.md"
    temporary = report.with_suffix(".tmp")
    temporary.write_text("\n".join(description), encoding="utf-8")
    write_json(OUTPUT / "five_seed_summary.json", summary)
    temporary.replace(report)
    print("\n".join(description), flush=True)


def main() -> None:
    """Run paired training under a fixed plan, then generate the results table."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    settings.update({"weights_dir": str(ROOT / "weights"), "sync": False, "tensorboard": False})
    plan = {
        "seeds": list(SEEDS),
        "models": {variant: config.name for variant, config in CONFIGS.items()},
        "source": SOURCE.name,
        "sha256": {
            path.name: sha256(path.read_bytes()).hexdigest() for path in (SOURCE, DATA, *CONFIGS.values())
        },
        "train": TRAIN,
        "train_loader_pin_memory": False,
        "test": TEST,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    plan_file = OUTPUT / "plan.json"
    if plan_file.is_file() and json.loads(plan_file.read_text(encoding="utf-8")) != plan:
        raise RuntimeError(f"Existing run has a different experimental plan: {plan_file}")
    write_json(plan_file, plan)

    results = []
    for seed in SEEDS:
        for variant in CONFIGS:
            results.append(run_one(variant, seed))
            write_json(OUTPUT / "seed_results.json", results)
            gc.collect()
            torch.cuda.empty_cache()
    for result in results:
        checkpoint = OUTPUT / result["checkpoint"]
        val_path = checkpoint.parents[1] / "validation_metrics.json"
        selection = result.pop("validation")
        result["selection_validation"] = selection
        result["val_images"] = 162
        if val_path.is_file():
            result["val"] = json.loads(val_path.read_text(encoding="utf-8"))
        else:
            result["val"] = evaluate(checkpoint, "val", result["val_images"])
            write_json(val_path, result["val"])
        print(f"Validation evaluation finished for {checkpoint.parents[1].name}", flush=True)
    write_json(OUTPUT / "seed_results.json", results)
    summarize(results)


if __name__ == "__main__":
    main()

