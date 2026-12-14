# AMC-YOLO

Surface defect detection using a modified [Ultralytics](https://github.com/ultralytics/ultralytics) codebase.

[Download the project as a ZIP](https://github.com/250810520/yolov11-AMC/archive/refs/heads/main.zip)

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
