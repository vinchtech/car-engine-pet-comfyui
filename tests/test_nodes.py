from __future__ import annotations

import os
import sys
import types
import unittest
import torch


def _install_fake_comfy_module() -> None:
    if "comfy" in sys.modules:
        return

    comfy_module = types.ModuleType("comfy")
    nested_module = types.ModuleType("comfy.nested_tensor")

    def _nested_tensor(values):
        # This implementation is only used when nested LATENT paths are exercised.
        if not values:
            raise ValueError("values must not be empty")
        return values[0]

    nested_module.NestedTensor = _nested_tensor
    comfy_module.nested_tensor = nested_module

    sys.modules["comfy"] = comfy_module
    sys.modules["comfy.nested_tensor"] = nested_module


_install_fake_comfy_module()
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from nodes import CEPRegionalDenoiseLatent, CEPImageOutput  # noqa: E402


class _NestedImage:
    is_nested = True

    def __init__(self, images):
        self._images = tuple(images)

    def unbind(self):
        return self._images


class TestCEPImageOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.node = CEPImageOutput()

    def test_emit_preserves_all_nested_3d_frames(self) -> None:
        images = _NestedImage(
            [
                torch.ones((2, 2, 3), dtype=torch.float32),
                torch.ones((2, 2, 3), dtype=torch.float32) * 0.25,
            ]
        )
        result = self.node.emit(images)

        self.assertIn("images", result)
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual(len(result["result"]), 2)
        self.assertEqual(len(result["ui"]["images"]), 2)

    def test_emit_preserves_all_nested_4d_frames(self) -> None:
        images = _NestedImage(
            [
                torch.ones((1, 2, 2, 3), dtype=torch.float32),
                torch.ones((1, 2, 2, 3), dtype=torch.float32) * 0.5,
            ]
        )
        result = self.node.emit(images)

        self.assertEqual(len(result["images"]), 2)

    def test_emit_preserves_all_dense_5d_frames(self) -> None:
        images = torch.ones((2, 1, 2, 2, 3), dtype=torch.float32)
        result = self.node.emit(images)

        self.assertEqual(len(result["images"]), 2)


class TestCEPRegionalDenoiseLatent(unittest.TestCase):
    def setUp(self) -> None:
        self.node = CEPRegionalDenoiseLatent()

    def test_apply_preserves_tensor_shape(self) -> None:
        latent = {"samples": torch.zeros((1, 4, 2, 2), dtype=torch.float32)}
        background_mask = torch.zeros((1, 2, 2), dtype=torch.float32)

        (output,) = self.node.apply(latent, background_mask, 0.2, 0.8, seed=42)
        self.assertIn("samples", output)
        self.assertEqual(tuple(output["samples"].shape), (1, 4, 2, 2))

    def test_apply_is_deterministic_with_seed(self) -> None:
        latent = {"samples": torch.zeros((1, 4, 2, 2), dtype=torch.float32)}
        mask = torch.zeros((1, 2, 2), dtype=torch.float32)

        (first,) = self.node.apply(latent, mask, 0.2, 0.8, seed=123)
        (second,) = self.node.apply(latent, mask, 0.2, 0.8, seed=123)

        self.assertTrue(torch.equal(first["samples"], second["samples"]))

    def test_apply_rejects_non_latent_input(self) -> None:
        with self.assertRaises(ValueError):
            self.node.apply({"wrong": torch.tensor(0.0)}, torch.zeros((2, 2)), 0.2, 0.8, 0)


if __name__ == "__main__":
    unittest.main()
