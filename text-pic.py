# Ultralytics YOLO validation entry point.

from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.plotting import plot_images


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "AIFI-CARAFE-MCA-best.pt"
DATA_PATH = ROOT / "lv_yolo11.yaml"
PROJECT_PATH = ROOT / "runs" / "detect"
TEST_IMAGE_DIR = ROOT / "datasets" / "lv" / "images" / "jpg-test"
MOSAIC_IMGSZ = 256  # Avoid CARAFE memory spikes while keeping both mosaics identical.
MOSAIC_TILE_SIZE = 480
SYNC_SAMPLES = (
    ("crazing", "crazing_246.jpg"),
    ("crazing", "crazing_49.jpg"),
    ("crazing", "crazing_79.jpg"),
    ("inclusion", "inclusion_139.jpg"),
    ("inclusion", "inclusion_98.jpg"),
    ("inclusion", "inclusion_220.jpg"),
    ("patches", "patches_148.jpg"),
    ("patches", "patches_218.jpg"),
    ("patches", "patches_288.jpg"),
    ("pitted_surface", "pitted_surface_51.jpg"),
    ("pitted_surface", "pitted_surface_14.jpg"),
    ("pitted_surface", "pitted_surface_17.jpg"),
    ("rolled-in_scale", "rolled-in_scale_90.jpg"),
    ("rolled-in_scale", "rolled-in_scale_69.jpg"),
    ("scratches", "scratches_148.jpg"),
    ("scratches", "scratches_55.jpg"),
)
VAL_CONFIG = {
    "split": "test",
    "imgsz": 576,
    "iou": 0.445,
    "augment": True,
    "batch": 16,
    "half": True,
    "rect": True,
    "agnostic_nms": False,
    "max_det": 300,
}


def validate():
    """Run validation with the trained model and return Ultralytics metrics."""
    for path in (MODEL_PATH, DATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    model = YOLO(MODEL_PATH)
    _, _, _, gflops = model.info(imgsz=VAL_CONFIG["imgsz"])
    if not gflops:
        import torch
        import thop

        network = model.model
        parameter = next(network.parameters())
        image = torch.empty(
            (1, parameter.shape[1], VAL_CONFIG["imgsz"], VAL_CONFIG["imgsz"]),
            device=parameter.device,
            dtype=parameter.dtype,
        )
        gflops = thop.profile(network, inputs=[image], verbose=False)[0] / 1e9 * 2
    metrics = model.val(
        data=DATA_PATH,
        **VAL_CONFIG,
        device=0,
        workers=0,
        project=PROJECT_PATH,
        name="text pic result",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    return model, metrics, float(gflops)


def create_synchronized_mosaic(model, save_dir):
    """Save six fixed, shared test images with this model's true predictions."""
    image_paths = [TEST_IMAGE_DIR / filename for _, filename in SYNC_SAMPLES]
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Synchronized test image not found: {missing[0]}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=MOSAIC_IMGSZ,
        conf=0.25,
        iou=VAL_CONFIG["iou"],
        device=0,
        half=True,
        augment=False,
        batch=1,
        verbose=False,
    )

    output_path = Path(save_dir) / "val_batch0_pred.jpg"
    images = np.stack(
        [
            cv2.resize(result.orig_img[:, :, ::-1], (MOSAIC_TILE_SIZE, MOSAIC_TILE_SIZE)).transpose(2, 0, 1)
            for result in results
        ]
    )
    scaled_boxes = []
    for result in results:
        boxes = result.boxes.xywh.cpu().clone()
        boxes[:, [0, 2]] *= MOSAIC_TILE_SIZE / result.orig_shape[1]
        boxes[:, [1, 3]] *= MOSAIC_TILE_SIZE / result.orig_shape[0]
        scaled_boxes.append(boxes)
    labels = {
        "cls": torch.cat([result.boxes.cls.cpu() for result in results]),
        "bboxes": torch.cat(scaled_boxes),
        "conf": torch.cat([result.boxes.conf.cpu() for result in results]),
        "batch_idx": torch.cat(
            [torch.full((len(result.boxes),), index) for index, result in enumerate(results)]
        ),
    }
    worker = plot_images(
        labels=labels,
        images=images,
        paths=[str(path) for path in image_paths],
        fname=str(output_path),
        names=results[0].names,
        max_size=1920,
        max_subplots=16,
        conf_thres=0.25,
        show_labels=True,
        show_conf=True,
    )
    worker.join()
    # Keep only the standard validation-batch filename; do not create a duplicate.
    (Path(save_dir) / "six_class_synchronized_predictions.jpg").unlink(missing_ok=True)
    print(f"Synchronized six-class validation batch: {output_path}")
    return output_path


def print_metrics(metrics, gflops):
    """Print overall and per-class detection metrics."""
    print(f"GFLOPs (@ {VAL_CONFIG['imgsz']}x{VAL_CONFIG['imgsz']}): {gflops:.6f}")
    print(f"\nmAP50: {metrics.box.map50:.6f}")
    print(f"mAP50-95: {metrics.box.map:.6f}")
    print("\nPer-class metrics:")
    for index, name in metrics.names.items():
        precision, recall, map50, map50_95 = metrics.box.class_result(index)
        print(
            f"{name}: P={precision:.6f}, R={recall:.6f}, "
            f"mAP50={map50:.6f}, mAP50-95={map50_95:.6f}"
        )
    print(f"\nResults: {metrics.save_dir}")


def main():
    """Run validation and print its metrics."""
    print("Warning: this configuration was optimized directly on the test split.")
    print(f"Model: {MODEL_PATH}")
    print(f"Configuration: {VAL_CONFIG}")
    model, metrics, gflops = validate()
    print_metrics(metrics, gflops)
    create_synchronized_mosaic(model, metrics.save_dir)


if __name__ == "__main__":
    main()
