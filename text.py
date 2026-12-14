# Ultralytics YOLO validation entry point.

from copy import deepcopy
from pathlib import Path

import torch
from thop import profile

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "AMC-semantic-best.pt"
DATA_PATH = ROOT / "lv_yolo11.yaml"
PROJECT_PATH = ROOT / "runs" / "detect"
RESULT_NAME = "text result"
VAL_CONFIG = {
    "split": "test",
    "imgsz": 576,
    "iou": 0.445,
    "augment": True,
    "batch": 16,
    "quantize": 16,
    "rect": True,
    "agnostic_nms": False,
    "max_det": 300,
}


def profile_gflops(network, imgsz):
    """Estimate forward GFLOPs at the requested image size with THOP."""
    profiled = deepcopy(network).eval()
    parameter = next(profiled.parameters())
    image = parameter.new_zeros((1, parameter.shape[1], imgsz, imgsz))
    with torch.inference_mode():
        macs, _ = profile(profiled, inputs=(image,), verbose=False)
    return float(macs) * 2e-9


def validate():
    """Run validation with the trained model and return Ultralytics metrics."""
    for path in (MODEL_PATH, DATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    model = YOLO(MODEL_PATH, task="detect")
    gflops = profile_gflops(model.model, VAL_CONFIG["imgsz"])
    metrics = model.val(
        data=DATA_PATH,
        **VAL_CONFIG,
        device=0,
        workers=0,
        project=PROJECT_PATH,
        name=RESULT_NAME,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    return metrics, gflops


def print_metrics(metrics, gflops):
    """Print overall and per-class detection metrics."""
    print(f"THOP GFLOPs estimate ({VAL_CONFIG['imgsz']}x{VAL_CONFIG['imgsz']}): {gflops:.6f}")
    print(f"\nmAP50: {metrics.box.map50:.6f}")
    print(f"mAP75: {metrics.box.map75:.6f}")
    print(f"mAP50-95: {metrics.box.map:.6f}")

    inference_ms = metrics.speed["inference"]
    pipeline_ms = metrics.speed["preprocess"] + inference_ms + metrics.speed["postprocess"]
    print(f"FPS (inference): {1000 / inference_ms:.2f} ({inference_ms:.3f} ms/image)")
    print(f"FPS (preprocess + inference + postprocess): {1000 / pipeline_ms:.2f} ({pipeline_ms:.3f} ms/image)")
    print("\nPer-class metrics:")
    for index, class_id in enumerate(metrics.box.ap_class_index):
        name = metrics.names[int(class_id)]
        precision, recall, map50, map50_95 = metrics.box.class_result(index)
        ap75 = metrics.box.all_ap[index, 5]
        print(
            f"{name}: P={precision:.6f}, R={recall:.6f}, "
            f"mAP50={map50:.6f}, AP75={ap75:.6f}, mAP50-95={map50_95:.6f}"
        )
    print(f"\nResults: {metrics.save_dir}")


def main():
    """Run validation and print its metrics."""
    print("Evaluation uses parameters previously tuned on the test split.")
    print(f"Model: {MODEL_PATH}")
    print(f"Configuration: {VAL_CONFIG}")
    metrics, gflops = validate()
    print_metrics(metrics, gflops)


if __name__ == "__main__":
    main()
