from __future__ import annotations

import os
import sys
import types
import unittest
import torch


def _install_fake_comfy_module() -> None:
    if "comfy" in sys.modules:
        return

    class _MockNestedTensor:
        is_nested = True

        def __init__(self, values):
            self._values = tuple(values)

        def unbind(self):
            return self._values

    comfy_module = types.ModuleType("comfy")
    nested_module = types.ModuleType("comfy.nested_tensor")

    def _nested_tensor(values):
        return _MockNestedTensor(values)

    nested_module.NestedTensor = _nested_tensor
    comfy_module.nested_tensor = nested_module

    sys.modules["comfy"] = comfy_module
    sys.modules["comfy.nested_tensor"] = nested_module


_install_fake_comfy_module()
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from nodes import CEPRegionalDenoiseLatent, CEPImageOutput  # noqa: E402


_REAL_LATENT_DENSE = {
    "samples": torch.tensor(
        [
            [
                [[1.0, -0.5], [0.2, 0.8]],
                [[-1.0, 0.0], [1.2, -0.3]],
                [[0.5, 0.25], [-0.4, 0.9]],
                [[-0.7, 0.1], [0.4, -0.2]],
            ]
        ],
        dtype=torch.float32,
    ),
    "meta": {"batch_size": 1, "guidance": "mock"},
}

_REAL_MASK_DENSE = torch.tensor(
    [[
        [1.0, 0.0],
        [0.25, 0.75],
    ]],
    dtype=torch.float32,
)

_REAL_IMAGE_DENSE = torch.tensor(
    [
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        ],
        [
            [[0.2, 0.4, 0.6], [0.1, 0.2, 0.3]],
            [[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]],
        ],
    ],
    dtype=torch.float32,
)

_REAL_IMAGE_DENSE_BATCH = _REAL_IMAGE_DENSE.unsqueeze(1).repeat(1, 1, 1, 1, 1)


class _MockNestedTensor:
    is_nested = True

    def __init__(self, tensors):
        self._tensors = tuple(tensors)

    def unbind(self):
        return self._tensors


class _RealMockDataMixin:
    @staticmethod
    def make_nested_latent():
        return _MockNestedTensor(
            [
                torch.tensor(
                    [
                        [
                            [[0.5, -0.5], [0.0, 0.75]],
                            [[-0.2, 0.25], [0.4, -0.1]],
                            [[1.0, -1.0], [0.3, 0.6]],
                            [[-0.6, 0.2], [0.8, -0.3]],
                        ]
                    ],
                    dtype=torch.float32,
                ),
                torch.tensor(
                    [
                        [
                            [[-0.2, 0.2], [0.3, -0.4]],
                            [[0.1, -0.6], [0.7, 0.2]],
                            [[-0.7, 0.5], [0.9, -0.8]],
                            [[0.4, -0.9], [0.05, 0.33]],
                        ]
                    ],
                    dtype=torch.float32,
                ),
            ]
        )

    @staticmethod
    def make_nested_mask():
        return _MockNestedTensor(
            [
                torch.tensor([[1.0, 0.0], [0.5, 0.0]], dtype=torch.float32),
                torch.tensor([[0.0, 1.0], [1.0, 0.25]], dtype=torch.float32),
            ]
        )

    @staticmethod
    def make_nested_images_3d():
        return _MockNestedTensor(
            [
                torch.tensor(
                    [
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                        [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
                    ],
                    dtype=torch.float32,
                ),
                torch.tensor(
                    [
                        [[0.2, 0.1, 0.2], [0.3, 0.4, 0.5]],
                        [[0.6, 0.7, 0.8], [0.9, 1.0, 0.0]],
                    ],
                    dtype=torch.float32,
                ),
            ]
        )

    @staticmethod
    def make_nested_images_hwc():
        return _MockNestedTensor(
            [
                torch.tensor(
                    [
                        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                        [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
                    ],
                    dtype=torch.float32,
                ).unsqueeze(0),
                torch.tensor(
                    [
                        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                        [[0.7, 0.8, 0.9], [1.0, 0.5, 0.0]],
                    ],
                    dtype=torch.float32,
                ).unsqueeze(0),
            ]
        )


class TestCEPImageOutput(unittest.TestCase, _RealMockDataMixin):
    def setUp(self) -> None:
        self.node = CEPImageOutput()

    def test_emit_preserves_real_nested_3d_frames(self) -> None:
        images = self.make_nested_images_3d()
        result = self.node.emit(images)

        self.assertIn("images", result)
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual(len(result["result"]), 2)
        self.assertEqual(len(result["ui"]["images"]), 2)

    def test_emit_preserves_real_nested_hwc_frames(self) -> None:
        images = self.make_nested_images_hwc()
        result = self.node.emit(images)

        self.assertEqual(len(result["ui"]["images"]), 2)
        self.assertEqual(len(result["result"]), 2)

    def test_emit_preserves_real_dense_5d_frames(self) -> None:
        dense = _REAL_IMAGE_DENSE.unsqueeze(1)
        result = self.node.emit(dense)

        self.assertEqual(len(result["images"]), 2)
        self.assertTrue(result["images"][0]["data"].startswith("data:image/png;base64,"))


class TestCEPRegionalDenoiseLatent(unittest.TestCase, _RealMockDataMixin):
    def setUp(self) -> None:
        self.node = CEPRegionalDenoiseLatent()

    def test_apply_preserves_extra_latent_fields(self) -> None:
        source = {
            "samples": _REAL_LATENT_DENSE["samples"].clone(),
            "meta": dict(_REAL_LATENT_DENSE["meta"]),
            "seed_hint": 1234,
        }
        (output,) = self.node.apply(source, _REAL_MASK_DENSE, 0.2, 0.8, seed=99)
        self.assertEqual(output["seed_hint"], 1234)
        self.assertIn("samples", output)

    def test_apply_real_dense_deterministic_with_seed(self) -> None:
        (first,) = self.node.apply(
            {"samples": _REAL_LATENT_DENSE["samples"].clone()},
            _REAL_MASK_DENSE,
            0.2,
            0.8,
            seed=123,
        )
        (second,) = self.node.apply(
            {"samples": _REAL_LATENT_DENSE["samples"].clone()},
            _REAL_MASK_DENSE,
            0.2,
            0.8,
            seed=123,
        )
        self.assertTrue(torch.equal(first["samples"], second["samples"]))

    def test_apply_real_nested_latent_and_mask(self) -> None:
        latent = {"samples": self.make_nested_latent()}
        mask = self.make_nested_mask()
        (output,) = self.node.apply(latent, mask, 0.2, 0.8, seed=17)
        out_samples = output["samples"]
        self.assertTrue(getattr(out_samples, "is_nested", False))
        self.assertEqual(len(out_samples.unbind()), 2)


if __name__ == "__main__":
    unittest.main()
