# AMC-YOLO

Surface defect detection using a modified [Ultralytics](https://github.com/ultralytics/ultralytics) codebase.

## Downloads

- [All code, weights and six datasets](https://github.com/250810520/yolov11-AMC/archive/refs/heads/main.zip) · approximately 4.12 GB extracted
- [Code, weights and the lv dataset](https://github.com/250810520/yolov11-AMC/archive/8f58f563619bec09f31bf52920d72371c65c7d8b.zip) · 61 MB ZIP

The smaller download includes the files used in the CPU example below.

### Dataset splits

The counts refer to image files. Each image has a matching YOLO annotation file in the corresponding labels directory.

| Folder under `datasets/` | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| lv | 1,458 | 162 | 180 | 1,800 |
| Aluminium data | 1,508 | 188 | 189 | 1,885 |
| Bearing data | 868 | 108 | 109 | 1,085 |
| cloth_811 | 1,691 | 211 | 211 | 2,113 |
| VOC2007 data | 2,501 | 2,510 | 2,510 | 7,521 |
| Wood data | 3,470 | 992 | 495 | 4,957 |
| **Total** | **11,496** | **4,171** | **3,694** | **19,361** |

## Getting started

Extract the archive and open a terminal in the directory containing `pyproject.toml`. In a dedicated Python environment, install the local package so that the custom layers are available.

```bash
python -m pip install -e .
```

For a CPU inference example, run the following Python code from the project root.

```python
from pathlib import Path
from ultralytics import YOLO

model = YOLO("AMC-semantic-best.pt")
image = next(Path("datasets/lv/images/jpg-test").glob("*.jpg"))
result = model.predict(source=str(image), device="cpu", save=True)[0]
print(result.boxes)
```

## Project files

- `AMC.yaml` and `AMC-semantic.yaml` contain the model configurations.
- `text.py` evaluates `AMC-semantic-best.pt` on the test split defined in `lv_yolo11.yaml`.
- `train.py` trains the YOLO11n baseline from `yolo11n.pt`.
- `train_semantic_multiseed.py` and `train_yolo11_aifi_carafe_mca.py` contain additional training procedures.

Check checkpoint names, hardware options and input paths before running the experiment scripts. Some scripts expect a CUDA device or additional experiment-specific files.

## License and attribution

The code retains the [GNU AGPL v3 license](LICENSE) of the upstream Ultralytics project. The supplied datasets and pretrained weights remain subject to their respective terms. See [CITATION.cff](CITATION.cff) for the upstream software citation.
