import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_yolo11_aifi_carafe_mca as training


class TestPathContracts(unittest.TestCase):
    def test_paths_and_run_names_match_the_reproducible_contract(self):
        """Catch a source, dataset, output, or run-name path drifting from the specified layout."""
        root = Path(training.__file__).resolve().parent

        self.assertEqual(training.ROOT, root)
        self.assertEqual(training.DATA_YAML, root / "lv_yolo11.yaml")
        self.assertEqual(training.PROJECT_DIR, root / "runs/detect")
        self.assertEqual(training.PRETRAINED_WEIGHTS, root / "AIFI-CARAFE-MCA-best.pt")
        self.assertEqual(
            training.STAGE1_MAP50_WEIGHTS,
            root / "runs/detect/gaijin_aifi_carafe_mca_stage1_20260925/weights/best_map50.pt",
        )
        self.assertEqual(training.STAGE1_NAME, "gaijin_aifi_carafe_mca_stage1_20260925")
        self.assertEqual(training.STAGE2_NAME, "gaijin_aifi_carafe_mca_stage2_20260925")
        self.assertEqual(training.SMOKE_NAME, "gaijin_aifi_carafe_mca_smoke_20260925")


class TestTrainingParameters(unittest.TestCase):
    def _build_kwargs(self, stage, **overrides):
        builder = getattr(training, "build_train_kwargs", None)
        if not callable(builder):
            self.fail("training entry point does not expose build_train_kwargs")
        return builder(stage, **overrides)

    def test_stage1_parameters_match_the_reproducible_recipe(self):
        """Catch any silent change to the full Stage 1 training recipe."""
        root = Path(training.__file__).resolve().parent
        expected = {
            "data": root / "lv_yolo11.yaml",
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
            "project": root / "runs/detect",
            "name": "gaijin_aifi_carafe_mca_stage1_20260925",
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
        }

        self.assertEqual(self._build_kwargs("stage1"), expected)

    def test_stage2_parameters_match_the_reproducible_recipe(self):
        """Catch any silent change to the full Stage 2 fine-tuning recipe."""
        root = Path(training.__file__).resolve().parent
        expected = {
            "data": root / "lv_yolo11.yaml",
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
            "project": root / "runs/detect",
            "name": "gaijin_aifi_carafe_mca_stage2_20260925",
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
        }

        self.assertEqual(self._build_kwargs("stage2"), expected)

    def test_smoke_parameters_force_the_bounded_recipe(self):
        """Catch a smoke run that accidentally expands into a full training run."""
        root = Path(training.__file__).resolve().parent
        expected = {
            "data": root / "lv_yolo11.yaml",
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
            "plots": False,
            "project": root / "runs/detect",
            "name": "gaijin_aifi_carafe_mca_smoke_20260925",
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
        }

        self.assertEqual(self._build_kwargs("smoke"), expected)

    def test_explicit_epoch_and_fraction_overrides_change_only_those_values(self):
        """Catch ignored test controls or an override that mutates unrelated settings."""
        expected = self._build_kwargs("stage1")
        expected["epochs"] = 2
        expected["fraction"] = 0.25

        self.assertEqual(self._build_kwargs("stage1", epochs=2, fraction=0.25), expected)


class _FakeModel:
    def __init__(self):
        self.callbacks = []
        self.train_kwargs = None

    def add_callback(self, event, callback):
        self.callbacks.append((event, callback))

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return "not-trained"


class TestTrainingEntry(unittest.TestCase):
    def test_stage2_selects_stage1_map50_checkpoint_without_real_training(self):
        """Catch Stage 2 starting from the original source instead of Stage 1's best mAP50 checkpoint."""
        for name in ("STAGE1_MAP50_WEIGHTS", "PROJECT_DIR"):
            if not hasattr(training, name):
                self.fail(f"training entry point does not expose {name}")

        script_root = Path(training.__file__).resolve().parent
        self.assertEqual(
            training.STAGE1_MAP50_WEIGHTS,
            script_root / "runs/detect/gaijin_aifi_carafe_mca_stage1_20260925/weights/best_map50.pt",
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_yaml = root / "lv_yolo11.yaml"
            stage1_map50 = root / "runs/detect/stage1/weights/best_map50.pt"
            data_yaml.touch()
            stage1_map50.parent.mkdir(parents=True)
            stage1_map50.touch()
            fake_model = _FakeModel()

            with (
                patch.object(training, "DATA_YAML", data_yaml),
                patch.object(training, "STAGE1_MAP50_WEIGHTS", stage1_map50),
                patch.object(training, "PROJECT_DIR", root / "runs/detect"),
                patch.object(training, "build_model", return_value=fake_model) as build_model,
            ):
                result = training.train("stage2", epochs=1, fraction=0.25)

        build_model.assert_called_once_with(stage1_map50)
        self.assertEqual(result, "not-trained")
        self.assertEqual(fake_model.callbacks[0][0], "on_model_save")
        self.assertEqual(fake_model.train_kwargs["epochs"], 1)
        self.assertEqual(fake_model.train_kwargs["fraction"], 0.25)

    def test_missing_dataset_fails_before_model_construction(self):
        """Catch train() constructing a model before validating the dataset configuration."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_yaml = root / "missing.yaml"
            stage1_source = root / "AIFI-CARAFE-MCA-best.pt"
            stage1_source.touch()

            with (
                patch.object(training, "DATA_YAML", data_yaml),
                patch.object(training, "PRETRAINED_WEIGHTS", stage1_source),
                patch.object(training, "PROJECT_DIR", root / "runs/detect"),
                patch.object(training, "build_model") as build_model,
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError, re.escape(f"required dataset configuration is missing: {data_yaml}")
                ):
                    training.train("stage1")

        build_model.assert_not_called()

    def test_missing_stage_sources_fail_before_model_construction(self):
        """Catch Stage 1 or Stage 2 constructing a model before validating its selected source checkpoint."""
        for stage, source_attribute, filename in (
            ("stage1", "PRETRAINED_WEIGHTS", "AIFI-CARAFE-MCA-best.pt"),
            ("stage2", "STAGE1_MAP50_WEIGHTS", "best_map50.pt"),
        ):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data_yaml = root / "lv_yolo11.yaml"
                missing_source = root / filename
                data_yaml.touch()

                with (
                    patch.object(training, "DATA_YAML", data_yaml),
                    patch.object(training, source_attribute, missing_source),
                    patch.object(training, "PROJECT_DIR", root / "runs/detect"),
                    patch.object(training, "build_model") as build_model,
                ):
                    with self.assertRaisesRegex(
                        FileNotFoundError, re.escape(f"required {stage} model source is missing: {missing_source}")
                    ):
                        training.train(stage)

                build_model.assert_not_called()

    def test_existing_full_stage_outputs_fail_before_model_construction(self):
        """Catch full Stage 1 or Stage 2 runs reaching model construction when their output already exists."""
        for stage, run_name in (
            ("stage1", "gaijin_aifi_carafe_mca_stage1_20260925"),
            ("stage2", "gaijin_aifi_carafe_mca_stage2_20260925"),
        ):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data_yaml = root / "lv_yolo11.yaml"
                stage1_source = root / "AIFI-CARAFE-MCA-best.pt"
                stage2_source = root / "best_map50.pt"
                project_dir = root / "runs/detect"
                output_dir = project_dir / run_name
                data_yaml.touch()
                stage1_source.touch()
                stage2_source.touch()
                output_dir.mkdir(parents=True)

                with (
                    patch.object(training, "DATA_YAML", data_yaml),
                    patch.object(training, "PRETRAINED_WEIGHTS", stage1_source),
                    patch.object(training, "STAGE1_MAP50_WEIGHTS", stage2_source),
                    patch.object(training, "PROJECT_DIR", project_dir),
                    patch.object(training, "build_model") as build_model,
                ):
                    with self.assertRaisesRegex(
                        FileExistsError,
                        re.escape(f"refusing to overwrite existing {stage} output directory: {output_dir}"),
                    ):
                        training.train(stage)

                build_model.assert_not_called()


class _FakeTrainer:
    def __init__(self, root):
        self.metrics = {}
        self.epoch = 0
        self.save_dir = root
        self.wdir = root / "weights"
        self.wdir.mkdir()
        self.last = self.wdir / "last.pt"


class TestMap50Checkpoint(unittest.TestCase):
    def test_only_strict_improvements_replace_checkpoint_and_metadata(self):
        """Catch equal or worse mAP50 values overwriting the winning checkpoint."""
        callback_type = getattr(training, "Map50Checkpoint", None)
        if not callable(callback_type):
            self.fail("training entry point does not expose Map50Checkpoint")

        with tempfile.TemporaryDirectory() as directory:
            trainer = _FakeTrainer(Path(directory))
            callback = callback_type()

            trainer.last.write_text("first", encoding="utf-8")
            trainer.epoch = 2
            trainer.metrics["metrics/mAP50(B)"] = 0.4
            callback(trainer)

            checkpoint = trainer.wdir / "best_map50.pt"
            metadata = trainer.save_dir / "best_map50.json"
            self.assertEqual(checkpoint.read_text(encoding="utf-8"), "first")
            self.assertEqual(json.loads(metadata.read_text(encoding="utf-8")), {"epoch": 2, "map50": 0.4})

            trainer.last.write_text("must-not-win", encoding="utf-8")
            for epoch, map50 in ((3, 0.4), (4, 0.3), (5, float("nan")), (6, float("inf"))):
                trainer.epoch = epoch
                trainer.metrics["metrics/mAP50(B)"] = map50
                callback(trainer)

            self.assertEqual(checkpoint.read_text(encoding="utf-8"), "first")
            self.assertEqual(json.loads(metadata.read_text(encoding="utf-8")), {"epoch": 2, "map50": 0.4})

            trainer.last.write_text("second", encoding="utf-8")
            trainer.epoch = 7
            trainer.metrics["metrics/mAP50(B)"] = 0.6
            callback(trainer)

            self.assertEqual(checkpoint.read_text(encoding="utf-8"), "second")
            self.assertEqual(json.loads(metadata.read_text(encoding="utf-8")), {"epoch": 7, "map50": 0.6})


if __name__ == "__main__":
    unittest.main()
