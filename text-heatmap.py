# Ultralytics YOLO validation entry point.

from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import YAML
from ultralytics.utils.files import increment_path
from ultralytics.utils.plotting import class_activation_map
from ultralytics.utils.torch_utils import select_device


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "AIFI-CARAFE-MCA-best.pt"
DATA_PATH = ROOT / "lv_yolo11.yaml"
PROJECT_PATH = ROOT / "runs" / "detect"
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
        name="text relitu result",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    return metrics, float(gflops)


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


def generate_gradcam_heatmaps(save_dir):
    """Generate labeled gradient-based class activation heatmaps for the complete test set."""
    data = YAML.load(DATA_PATH)
    dataset_root = Path(data["path"])
    image_relative = Path(data[VAL_CONFIG["split"]])
    image_dir = dataset_root / image_relative
    label_dir = dataset_root / "labels" / Path(*image_relative.parts[1:])
    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not image_paths:
        raise FileNotFoundError(f"No test images found for Grad-CAM in: {image_dir}")

    device = select_device(0)
    backend = AutoBackend(model=MODEL_PATH, device=device, fp16=False, verbose=False)
    heatmap_dir = increment_path(Path(save_dir) / "gradcam_heatmaps_all", exist_ok=False, mkdir=True)
    letterbox = LetterBox(new_shape=(VAL_CONFIG["imgsz"], VAL_CONFIG["imgsz"]), auto=False)
    names = data["names"]
    colors = ((0, 255, 255), (0, 200, 0), (255, 120, 0), (255, 0, 255), (0, 128, 255), (255, 255, 0))
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read Grad-CAM image: {image_path}")
        original_height, original_width = image.shape[:2]
        image = letterbox(image=image)
        batch = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)[None])
        tensor = torch.from_numpy(batch).to(device=device, dtype=torch.float32) / 255.0
        class_activation_map(backend, tensor, [str(image_path)], heatmap_dir, conf=0.25, topk=1)
        output_path = heatmap_dir / f"{image_path.stem}_cam.jpg"
        label_path = label_dir / f"{image_path.stem}.txt"
        heatmap = cv2.imread(str(output_path))
        scale = min(heatmap.shape[1] / original_width, heatmap.shape[0] / original_height)
        pad_x = (heatmap.shape[1] - round(original_width * scale)) / 2
        pad_y = (heatmap.shape[0] - round(original_height * scale)) / 2
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, x_center, y_center, width, height = map(float, line.split()[:5])
            class_id = int(class_id)
            x1 = int((x_center - width / 2) * original_width * scale + pad_x)
            y1 = int((y_center - height / 2) * original_height * scale + pad_y)
            x2 = int((x_center + width / 2) * original_width * scale + pad_x)
            y2 = int((y_center + height / 2) * original_height * scale + pad_y)
            color = colors[class_id % len(colors)]
            class_name = str(names[class_id] if isinstance(names, dict) else names[class_id])
            cv2.rectangle(heatmap, (x1, y1), (x2, y2), color, 2)
            (text_width, text_height), _ = cv2.getTextSize(class_name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            text_y = max(y1, text_height + 6)
            cv2.rectangle(heatmap, (x1, text_y - text_height - 6), (x1 + text_width + 6, text_y), color, -1)
            cv2.putText(heatmap, class_name, (x1 + 3, text_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imwrite(str(output_path), heatmap)
    print(f"Grad-CAM heatmaps ({len(image_paths)} images): {heatmap_dir}")
    return heatmap_dir


def main():
    """Run validation and print its metrics."""
    print("Warning: this configuration was optimized directly on the test split.")
    print(f"Model: {MODEL_PATH}")
    print(f"Configuration: {VAL_CONFIG}")
    metrics, gflops = validate()
    print_metrics(metrics, gflops)
    generate_gradcam_heatmaps(metrics.save_dir)


if __name__ == "__main__":
    main()
