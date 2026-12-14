import unittest
from pathlib import Path

import torch

from ultralytics import YOLO
from ultralytics.nn.modules import AIFI, CARAFE, MCA, Detect

MODEL_YAML = Path(__file__).parents[1] / "ultralytics/cfg/models/11/yolo11-aifi-carafe-mca.yaml"


class TestCARAFE(unittest.TestCase):
    def test_upsamples_and_backpropagates(self):
        """Catch wrong CARAFE output geometry or a detached reassembly path."""
        module = CARAFE(32, 24, scale=2)
        x = torch.randn(2, 32, 8, 10, requires_grad=True)

        y = module(x)

        self.assertEqual(y.shape, (2, 24, 16, 20))
        y.mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


class TestMCA(unittest.TestCase):
    def test_preserves_shape_and_backpropagates(self):
        """Catch changed MCA geometry or a detached attention path."""
        module = MCA(32)
        x = torch.randn(2, 32, 8, 10, requires_grad=True)

        y = module(x)

        self.assertEqual(y.shape, x.shape)
        self.assertFalse(torch.equal(y, x))
        y.mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


class TestImprovedYOLO11(unittest.TestCase):
    def test_builds_with_requested_module_counts(self):
        """Catch a missing replacement or MCA insertion in the model graph."""
        model = YOLO(MODEL_YAML, task="detect").model
        layers = list(model.modules())

        self.assertEqual(sum(isinstance(layer, AIFI) for layer in layers), 1)
        self.assertEqual(sum(isinstance(layer, CARAFE) for layer in layers), 2)
        self.assertEqual(sum(isinstance(layer, MCA) for layer in layers), 4)
        self.assertIsInstance(model.model[-1], Detect)

    def test_forward_produces_finite_predictions(self):
        """Catch broken Neck indices, channel propagation, or non-finite inference output."""
        model = YOLO(MODEL_YAML, task="detect").model.eval()

        with torch.no_grad():
            outputs = model(torch.randn(1, 3, 576, 576))

        predictions = outputs[0] if isinstance(outputs, tuple) else outputs
        self.assertEqual(predictions.shape[0], 1)
        self.assertTrue(torch.isfinite(predictions).all())


class TestTrainingEntry(unittest.TestCase):
    def test_build_model_preserves_complete_nc6_checkpoint(self):
        """Catch YAML-first loading that discards the checkpoint's six-class Detect head and state."""
        from train_yolo11_aifi_carafe_mca import PRETRAINED_WEIGHTS, build_model

        checkpoint_model = YOLO(PRETRAINED_WEIGHTS, task="detect")
        model = build_model(PRETRAINED_WEIGHTS)
        checkpoint_state = checkpoint_model.model.state_dict()
        model_state = model.model.state_dict()

        self.assertEqual(checkpoint_model.model.model[-1].nc, 6)
        self.assertEqual(model.model.yaml, checkpoint_model.model.yaml)
        self.assertEqual(model.model.model[-1].nc, 6)
        self.assertEqual(model.names, checkpoint_model.names)
        self.assertEqual(list(model_state), list(checkpoint_state))
        for name, expected in checkpoint_state.items():
            self.assertTrue(torch.equal(model_state[name], expected), f"checkpoint tensor changed: {name}")

    def test_build_model_loads_compatible_pretrained_weights(self):
        """Catch training that silently starts from random weights instead of the requested checkpoint."""
        from train_yolo11_aifi_carafe_mca import PRETRAINED_WEIGHTS, build_model

        model = build_model()

        self.assertTrue(str(model.model.yaml["yaml_file"]).endswith("yolo11-aifi-carafe-mca.yaml"))
        self.assertEqual(Path(model.model.pt_path).resolve(), PRETRAINED_WEIGHTS.resolve())


if __name__ == "__main__":
    unittest.main()
