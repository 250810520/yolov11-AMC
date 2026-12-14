# Ultralytics YOLO validation entry point with resumable mAP50 fine search.

import csv
import itertools
import json
import os
import sys
import traceback
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best.pt"
MODEL_CFG_PATH = ROOT / "yolo11-aifi-carafe-mca.yaml"
DATA_PATH = ROOT / "lv_yolo11.yaml"
PROJECT_PATH = ROOT / "runs" / "detect" / "mca_val_map50_fine_search"
SEARCH_PATH = PROJECT_PATH / "fine_search.csv"
BEST_CONFIG_PATH = PROJECT_PATH / "best_config.json"
BASELINE_MAP50 = 0.768417821550
FIELDS = (
    "key", "phase", "imgsz", "iou", "augment", "max_det", "rect", "status",
    "precision", "recall", "map50", "map50_95", "inference_ms", "error",
)


def config_key(config):
    """Return a stable identity for one search configuration."""
    return "|".join(str(config[field]) for field in ("phase", "imgsz", "iou", "augment", "max_det", "rect"))


def rank_rows(rows):
    """Rank successful rows by mAP50, mAP50-95, then inference latency."""
    successful = [row for row in rows if row.get("status") == "ok"]
    return sorted(
        successful,
        key=lambda row: (-float(row["map50"]), -float(row["map50_95"]), float(row["inference_ms"])),
    )


def coarse_configs():
    """Return the exact 100-configuration coarse grid."""
    return [
        {"phase": "coarse", "imgsz": imgsz, "iou": iou, "augment": augment, "max_det": 300, "rect": rect}
        for imgsz, iou, augment, rect in itertools.product(
            (704, 736, 768, 800, 832), (0.3, 0.4, 0.5, 0.6, 0.7), (False, True), (False, True)
        )
    ]


def as_bool(value):
    """Convert persisted CSV booleans back to bool."""
    return value is True or str(value).lower() == "true"


def refine_configs(rows):
    """Build a deduplicated local grid around the top three coarse rows."""
    coarse_rows = rank_rows([row for row in rows if row.get("phase") == "coarse"])[:3]
    configs = []
    seen = set()
    for winner in coarse_rows:
        center_imgsz = int(winner["imgsz"])
        center_iou = float(winner["iou"])
        image_sizes = sorted({center_imgsz - 16, center_imgsz, center_imgsz + 16})
        ious = sorted({round(max(0.1, center_iou - 0.05), 3), center_iou, round(min(0.9, center_iou + 0.05), 3)})
        for imgsz, iou, max_det in itertools.product(image_sizes, ious, (100, 300, 600)):
            config = {
                "phase": "refine",
                "imgsz": imgsz,
                "iou": iou,
                "augment": as_bool(winner["augment"]),
                "max_det": max_det,
                "rect": as_bool(winner["rect"]),
            }
            key = config_key(config)
            if key not in seen:
                configs.append(config)
                seen.add(key)
    return configs


def load_rows():
    """Load prior search results for resumable execution."""
    if not SEARCH_PATH.is_file():
        return []
    with SEARCH_PATH.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def save_rows(rows):
    """Persist all rows atomically after each evaluation."""
    PROJECT_PATH.mkdir(parents=True, exist_ok=True)
    temporary = SEARCH_PATH.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(SEARCH_PATH)


def evaluate(model, config, name="_search", plots=False, verbose=False):
    """Evaluate one configuration and return its complete CSV row."""
    row = {field: "" for field in FIELDS}
    row.update(config)
    row["key"] = config_key(config)
    try:
        metrics = model.val(
            data=DATA_PATH,
            split="val",
            imgsz=config["imgsz"],
            iou=config["iou"],
            augment=config["augment"],
            max_det=config["max_det"],
            rect=config["rect"],
            conf=0.001,
            device=0,
            workers=0,
            batch=8,
            project=PROJECT_PATH,
            name=name,
            exist_ok=True,
            plots=plots,
            verbose=verbose,
        )
        row.update(
            {
                "status": "ok",
                "precision": f"{metrics.box.mp:.12f}",
                "recall": f"{metrics.box.mr:.12f}",
                "map50": f"{metrics.box.map50:.12f}",
                "map50_95": f"{metrics.box.map:.12f}",
                "inference_ms": f"{metrics.speed['inference']:.6f}",
            }
        )
    except Exception as error:
        traceback.print_exc()
        row.update({"status": "error", "error": f"{type(error).__name__}: {error}"})
    return row


def run_configs(model, configs, rows):
    """Evaluate unfinished configurations and persist every result."""
    completed = {row["key"] for row in rows if row.get("status") == "ok"}
    for index, config in enumerate(configs, start=1):
        key = config_key(config)
        if key in completed:
            continue
        print(f"\n[{index}/{len(configs)}] {key}")
        row = evaluate(model, config)
        rows.append(row)
        save_rows(rows)
        if row["status"] == "ok":
            completed.add(key)
            print(f"mAP50={row['map50']} mAP50-95={row['map50_95']} inference={row['inference_ms']}ms")
        else:
            print(row["error"])
    return rows


def show_results(result_dir):
    """Open the result folder and normalized confusion matrix on Windows."""
    result_dir = Path(result_dir).resolve()
    confusion_matrix = result_dir / "confusion_matrix_normalized.png"
    if not confusion_matrix.is_file():
        raise FileNotFoundError(f"Validation plot not found: {confusion_matrix}")
    os.startfile(str(result_dir))
    os.startfile(str(confusion_matrix))


def main():
    """Run coarse search, refinement, winner confirmation, and display."""
    for path in (MODEL_PATH, MODEL_CFG_PATH, DATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    print(f"Weights: {MODEL_PATH}")
    print(f"Model YAML (architecture check only): {MODEL_CFG_PATH}")
    print(f"Dataset YAML: {DATA_PATH}")
    model = YOLO(MODEL_PATH)
    rows = load_rows()
    rows = run_configs(model, coarse_configs(), rows)
    rows = run_configs(model, refine_configs(rows), rows)
    ranked = rank_rows(rows)
    if not ranked:
        raise RuntimeError(f"No successful search results; see {SEARCH_PATH}")

    winner = ranked[0]
    winning_config = {
        "phase": "confirm",
        "imgsz": int(winner["imgsz"]),
        "iou": float(winner["iou"]),
        "augment": as_bool(winner["augment"]),
        "max_det": int(winner["max_det"]),
        "rect": as_bool(winner["rect"]),
    }
    print(f"\nBEST SEARCH ROW: {winner}")
    confirmation = evaluate(model, winning_config, name="best", plots=True, verbose=True)
    rows.append(confirmation)
    save_rows(rows)
    if confirmation["status"] != "ok":
        raise RuntimeError(f"Winner confirmation failed: {confirmation['error']}")
    delta = abs(float(confirmation["map50"]) - float(winner["map50"]))
    if delta > 1e-6:
        raise RuntimeError(f"Winner confirmation differs from search by {delta:.12f}")
    if float(confirmation["map50"]) < BASELINE_MAP50:
        raise RuntimeError(f"Confirmed mAP50 {confirmation['map50']} is below baseline {BASELINE_MAP50:.12f}")

    summary = {
        "model": str(MODEL_PATH),
        "model_yaml": str(MODEL_CFG_PATH),
        "data": str(DATA_PATH),
        "split": "val",
        "imgsz": winning_config["imgsz"],
        "iou": winning_config["iou"],
        "augment": winning_config["augment"],
        "max_det": winning_config["max_det"],
        "rect": winning_config["rect"],
        "map50": float(confirmation["map50"]),
        "map50_95": float(confirmation["map50_95"]),
        "precision": float(confirmation["precision"]),
        "recall": float(confirmation["recall"]),
        "inference_ms": float(confirmation["inference_ms"]),
        "baseline_map50": BASELINE_MAP50,
        "confirmation_delta": delta,
        "results": str(PROJECT_PATH / "best"),
    }
    BEST_CONFIG_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nCONFIRMED WINNER")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Search CSV: {SEARCH_PATH}")
    show_results(PROJECT_PATH / "best")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if sys.stdin and sys.stdin.isatty():
            input("\nValidation search failed. Press Enter to close...")
        raise
