from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import patch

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
    sample_module = types.ModuleType("comfy.sample")
    utils_module = types.ModuleType("comfy.utils")
    nested_module = types.ModuleType("comfy.nested_tensor")

    def _fix_empty_latent_channels(_model, latent, _downscale_ratio):
        return latent

    def _prepare_noise(latent_image, seed: int, _batch_inds=None):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        if getattr(latent_image, "is_nested", False):
            tensors = latent_image.unbind()
            noises = [torch.randn(t.shape, dtype=t.dtype, layout=t.layout, generator=generator) for t in tensors]
            return _MockNestedTensor(noises)

        return torch.randn(
            latent_image.shape,
            dtype=latent_image.dtype,
            layout=latent_image.layout,
            generator=generator,
        )

    def _unpatched_sample_custom(*_args, **_kwargs):
        raise AssertionError("sample_custom should be patched by tests.")

    sample_module.fix_empty_latent_channels = _fix_empty_latent_channels
    sample_module.prepare_noise = _prepare_noise
    sample_module.sample_custom = _unpatched_sample_custom
    utils_module.PROGRESS_BAR_ENABLED = False
    nested_module.NestedTensor = _MockNestedTensor

    comfy_module.sample = sample_module
    comfy_module.utils = utils_module
    comfy_module.nested_tensor = nested_module

    sys.modules["comfy"] = comfy_module
    sys.modules["comfy.sample"] = sample_module
    sys.modules["comfy.utils"] = utils_module
    sys.modules["comfy.nested_tensor"] = nested_module


_install_fake_comfy_module()
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from nodes import (  # noqa: E402
    CEPImageToMask,
    CEPLatentClearNoiseMask,
    CEPLatentSetNoiseMask,
    CEPMaskInvert,
    CEPMaskThreshold,
    CEPNextSeed,
    CEPRootSeed,
    CEPSamplerCustomAdvanced,
    CEPSDXLTurboRegionalSampler,
    CEPSDXLTurboSigmaWindow,
    CEPSigmasStepRange,
    CEPImageOutput,
    _sigmas_from_sdxl_turbo,
)


class _FakeModelSampling:
    def sigma(self, timesteps: torch.Tensor) -> torch.Tensor:
        return timesteps.to(torch.float32) / 1000.0


class _FakeModel:
    def __init__(self) -> None:
        self._sampling = _FakeModelSampling()

    def get_model_object(self, name: str):
        if name == "model_sampling":
            return self._sampling
        return None


def sample_euler_ancestral(*_args, **_kwargs):
    return None


class _AncestralSampler:
    sampler_function = sample_euler_ancestral


class TestSDXLTurboSigmas(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _FakeModel()

    def test_matches_discrete_sdturbo_scheduler_selection(self) -> None:
        sigmas = _sigmas_from_sdxl_turbo(self.model, 4, 0.9)
        expected = torch.tensor([0.899, 0.799, 0.699, 0.599, 0.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(sigmas, expected))

    def test_foreground_schedule_aligns_with_background_next_step(self) -> None:
        background = _sigmas_from_sdxl_turbo(self.model, 4, 1.0)
        foreground = _sigmas_from_sdxl_turbo(self.model, 4, 0.9)
        self.assertTrue(torch.allclose(background[1:4], foreground[0:3]))


class TestCEPSeedHelpers(unittest.TestCase):
    def test_root_seed_returns_input_value(self) -> None:
        node = CEPRootSeed()
        (seed,) = node.execute(123456789)
        self.assertEqual(seed, 123456789)

    def test_next_seed_increments_by_one(self) -> None:
        node = CEPNextSeed()
        (seed,) = node.execute(41)
        self.assertEqual(seed, 42)

    def test_next_seed_clamps_at_max(self) -> None:
        node = CEPNextSeed()
        max_seed = 0xFFFFFFFFFFFFFFFF
        (seed,) = node.execute(max_seed)
        self.assertEqual(seed, max_seed)

    def test_seed_nodes_are_deterministic(self) -> None:
        root = CEPRootSeed()
        next_seed = CEPNextSeed()

        (seed_a,) = root.execute(7)
        (seed_b,) = root.execute(7)
        (next_a,) = next_seed.execute(7)
        (next_b,) = next_seed.execute(7)

        self.assertEqual(seed_a, seed_b)
        self.assertEqual(next_a, next_b)


class TestCEPImageToMask(unittest.TestCase):
    def setUp(self) -> None:
        self.node = CEPImageToMask()

    def test_extracts_selected_rgb_channel(self) -> None:
        image = torch.tensor(
            [
                [
                    [[0.1, 0.4, 0.9], [0.2, 0.5, 0.8]],
                    [[0.3, 0.6, 0.7], [0.4, 0.7, 0.6]],
                ]
            ],
            dtype=torch.float32,
        )
        (mask,) = self.node.execute(image, "green")
        expected = image[..., 1]
        self.assertTrue(torch.equal(mask, expected))


class TestCEPSDXLTurboRegionalSampler(unittest.TestCase):
    def setUp(self) -> None:
        self.node = CEPSDXLTurboRegionalSampler()
        self.model = _FakeModel()
        self.latent = {
            "samples": torch.zeros((1, 4, 8, 8), dtype=torch.float32),
            "meta": {"name": "kept"},
        }
        self.background_mask = torch.tensor([[[1.0, 0.5], [0.25, 0.0]]], dtype=torch.float32)

    def test_steps_one_runs_two_alternating_passes(self) -> None:
        call_log = []

        def _sample_custom(*args, **kwargs):
            latent_image = args[7]
            call_log.append(
                {
                    "seed": kwargs["seed"],
                    "mask": kwargs["noise_mask"].clone(),
                    "sigmas": args[4].clone(),
                }
            )
            return latent_image + 0.1

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            (output,) = self.node.execute(
                self.model,
                True,
                13,
                1.0,
                "positive",
                "negative",
                "sampler",
                self.latent,
                self.background_mask,
                1,
                0.35,
            )

        self.assertEqual(len(call_log), 2)
        self.assertEqual(call_log[0]["seed"], 13)
        self.assertEqual(call_log[1]["seed"], 14)
        self.assertTrue(torch.equal(call_log[0]["mask"], self.background_mask))
        self.assertTrue(torch.equal(call_log[1]["mask"], 1.0 - self.background_mask))
        self.assertTrue(torch.equal(call_log[0]["sigmas"], _sigmas_from_sdxl_turbo(self.model, 1, 1.0)))
        self.assertTrue(torch.equal(call_log[1]["sigmas"], _sigmas_from_sdxl_turbo(self.model, 1, 0.35)))
        self.assertEqual(output["meta"], {"name": "kept"})
        self.assertFalse(torch.equal(output["samples"], self.latent["samples"]))

    def test_seed_offsets_cover_all_internal_passes(self) -> None:
        seeds: list[int] = []
        sigmas: list[torch.Tensor] = []

        def _sample_custom(*args, **kwargs):
            seeds.append(int(kwargs["seed"]))
            sigmas.append(args[4].clone())
            return args[7] + 0.01

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                True,
                21,
                1.0,
                "positive",
                "negative",
                "sampler",
                self.latent,
                self.background_mask,
                2,
                0.7,
            )

        self.assertEqual(seeds, [21, 22, 23, 24])
        self.assertEqual(len(sigmas), 4)

        background_expected = _sigmas_from_sdxl_turbo(self.model, 2, 1.0)
        foreground_expected = _sigmas_from_sdxl_turbo(self.model, 2, 0.7)
        self.assertTrue(torch.equal(sigmas[0], background_expected[0:2]))
        self.assertTrue(torch.equal(sigmas[1], foreground_expected[0:2]))
        self.assertTrue(torch.equal(sigmas[2], background_expected[1:3]))
        self.assertTrue(torch.equal(sigmas[3], foreground_expected[1:3]))

    def test_add_noise_true_only_applies_on_initial_background_pass(self) -> None:
        noises: list[torch.Tensor] = []

        def _sample_custom(*args, **kwargs):
            noises.append(args[1].clone())
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                True,
                42,
                1.0,
                "positive",
                "negative",
                "sampler",
                self.latent,
                self.background_mask,
                2,
                0.8,
            )

        self.assertEqual(len(noises), 4)
        self.assertFalse(torch.equal(noises[0], torch.zeros_like(noises[0])))
        for noise in noises[1:]:
            self.assertTrue(torch.equal(noise, torch.zeros_like(noise)))

    def test_add_noise_false_uses_zero_noise(self) -> None:
        noises: list[torch.Tensor] = []

        def _sample_custom(*args, **kwargs):
            noises.append(args[1].clone())
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                False,
                5,
                1.0,
                "positive",
                "negative",
                "sampler",
                self.latent,
                self.background_mask,
                1,
                0.2,
            )

        self.assertEqual(len(noises), 2)
        for noise in noises:
            self.assertTrue(torch.equal(noise, torch.zeros_like(noise)))

    def test_invalid_mask_shape_raises(self) -> None:
        invalid_mask = torch.zeros((1, 2, 2, 2), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "4D MASK tensors must have a singleton channel dimension"):
            self.node.execute(
                self.model,
                True,
                3,
                1.0,
                "positive",
                "negative",
                "sampler",
                self.latent,
                invalid_mask,
                1,
                0.5,
            )

    def test_ancestral_sampler_rejected_for_stepwise_execution(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not support ancestral samplers"):
            self.node.execute(
                self.model,
                True,
                3,
                1.0,
                "positive",
                "negative",
                _AncestralSampler(),
                self.latent,
                self.background_mask,
                1,
                0.5,
            )


class TestCEPSamplerCustomAdvanced(unittest.TestCase):
    def setUp(self) -> None:
        self.node = CEPSamplerCustomAdvanced()
        self.model = _FakeModel()
        self.latent = {
            "samples": torch.zeros((1, 4, 8, 8), dtype=torch.float32),
            "meta": {"name": "kept"},
        }

    def test_uses_input_sigmas(self) -> None:
        captured_sigmas: list[torch.Tensor] = []

        def _sample_custom(*args, **kwargs):
            captured_sigmas.append(args[4].clone())
            return args[7] + 0.05

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            (output,) = self.node.execute(
                self.model,
                "enable",
                "disable",
                1.0,
                11,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.7, 0.5, 0.3, 0.0], dtype=torch.float32),
                self.latent,
            )

        self.assertEqual(len(captured_sigmas), 1)
        self.assertTrue(torch.equal(captured_sigmas[0], torch.tensor([0.9, 0.7, 0.5, 0.3, 0.0], dtype=torch.float32)))
        self.assertEqual(output["meta"], {"name": "kept"})

    def test_uses_noise_mask_from_latent(self) -> None:
        captured_masks: list[torch.Tensor | None] = []
        latent = {
            "samples": torch.zeros((1, 4, 8, 8), dtype=torch.float32),
            "noise_mask": torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
        }

        def _sample_custom(*args, **kwargs):
            captured_masks.append(kwargs["noise_mask"])
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                "enable",
                "disable",
                1.0,
                12,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                latent,
            )

        self.assertEqual(len(captured_masks), 1)
        self.assertTrue(torch.equal(captured_masks[0], latent["noise_mask"]))

    def test_ancestral_sampler_rejected_for_stepwise_execution(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not support ancestral samplers"):
            self.node.execute(
                self.model,
                "enable",
                "disable",
                1.0,
                12,
                1.0,
                "positive",
                "negative",
                _AncestralSampler(),
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                self.latent,
            )

    def test_noise_strength_scales_prepared_noise(self) -> None:
        captured_noises: list[torch.Tensor] = []

        def _sample_custom(*args, **kwargs):
            captured_noises.append(args[1].clone())
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                "enable",
                "disable",
                1.0,
                123,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                self.latent,
            )
            self.node.execute(
                self.model,
                "enable",
                "disable",
                0.5,
                123,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                self.latent,
            )

        self.assertEqual(len(captured_noises), 2)
        self.assertTrue(torch.allclose(captured_noises[1], captured_noises[0] * 0.5))

    def test_noise_mode_disable_overrides_noise_strength(self) -> None:
        captured_noises: list[torch.Tensor] = []

        def _sample_custom(*args, **kwargs):
            captured_noises.append(args[1].clone())
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                "disable",
                "disable",
                1.0,
                123,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                self.latent,
            )

        self.assertEqual(len(captured_noises), 1)
        self.assertTrue(torch.equal(captured_noises[0], torch.zeros_like(captured_noises[0])))

    def test_continuation_enable_uses_perturbation_instead_of_full_reinject(self) -> None:
        call_inputs: list[dict[str, torch.Tensor]] = []

        def _sample_custom(*args, **kwargs):
            call_inputs.append(
                {
                    "noise": args[1].clone(),
                    "latent_samples_in": args[7].clone(),
                }
            )
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            (first_output,) = self.node.execute(
                self.model,
                "enable",
                "disable",
                1.0,
                777,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.7], dtype=torch.float32),
                self.latent,
            )
            self.node.execute(
                self.model,
                "enable",
                "disable",
                0.5,
                778,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.7, 0.5], dtype=torch.float32),
                first_output,
            )

        self.assertEqual(len(call_inputs), 2)
        self.assertFalse(torch.equal(call_inputs[0]["noise"], torch.zeros_like(call_inputs[0]["noise"])))
        self.assertTrue(torch.equal(call_inputs[1]["noise"], torch.zeros_like(call_inputs[1]["noise"])))
        self.assertFalse(torch.equal(call_inputs[1]["latent_samples_in"], first_output["samples"]))

    def test_continuation_perturbation_resizes_mask_to_latent(self) -> None:
        call_inputs: list[dict[str, torch.Tensor]] = []
        continued_latent = {
            "samples": torch.zeros((1, 4, 8, 8), dtype=torch.float32),
            "noise_mask": torch.ones((1, 16, 16), dtype=torch.float32),
            "_cep_chain_sampled": True,
        }

        def _sample_custom(*args, **kwargs):
            call_inputs.append(
                {
                    "noise": args[1].clone(),
                    "latent_samples_in": args[7].clone(),
                }
            )
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                "enable",
                "disable",
                0.5,
                900,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.7, 0.5], dtype=torch.float32),
                continued_latent,
            )

        self.assertEqual(len(call_inputs), 1)
        self.assertEqual(tuple(call_inputs[0]["latent_samples_in"].shape), (1, 4, 8, 8))

    def test_per_step_masked_mode_requires_background_mask(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires background_mask"):
            self.node.execute(
                self.model,
                "disable",
                "per_step_masked",
                1.0,
                123,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                self.latent,
            )

    def test_per_step_masked_renoise_uses_background_noise_mask(self) -> None:
        call_inputs: list[dict[str, torch.Tensor]] = []
        background_mask = torch.zeros((1, 8, 8), dtype=torch.float32)
        background_mask[:, :, :4] = 1.0

        def _sample_custom(*args, **kwargs):
            call_inputs.append(
                {
                    "noise": args[1].clone(),
                    "latent_samples_in": args[7].clone(),
                    "noise_mask": kwargs["noise_mask"].clone(),
                }
            )
            return args[7]

        with patch("nodes.comfy.sample.sample_custom", side_effect=_sample_custom):
            self.node.execute(
                self.model,
                "disable",
                "per_step_masked",
                0.75,
                4242,
                1.0,
                "positive",
                "negative",
                "sampler",
                torch.tensor([0.9, 0.0], dtype=torch.float32),
                self.latent,
                background_mask,
            )

        self.assertEqual(len(call_inputs), 1)
        self.assertTrue(torch.equal(call_inputs[0]["noise"], torch.zeros_like(call_inputs[0]["noise"])))

        expected_noise_mask = background_mask
        self.assertTrue(torch.equal(call_inputs[0]["noise_mask"], expected_noise_mask))

        background_region = call_inputs[0]["latent_samples_in"][:, :, :, :4]
        foreground_region = call_inputs[0]["latent_samples_in"][:, :, :, 4:]
        self.assertGreater(torch.count_nonzero(background_region).item(), 0)
        self.assertTrue(torch.equal(foreground_region, torch.zeros_like(foreground_region)))


class TestCEPExperimentPrimitives(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _FakeModel()
        self.latent = {
            "samples": torch.zeros((1, 4, 8, 8), dtype=torch.float32),
            "meta": {"name": "kept"},
        }
        self.mask = torch.tensor([[[1.0, 0.25], [0.0, 0.75]]], dtype=torch.float32)

    def test_sigmas_step_range_slices_and_can_force_zero(self) -> None:
        node = CEPSigmasStepRange()
        sigmas = torch.tensor([0.9, 0.7, 0.5, 0.3, 0.0], dtype=torch.float32)

        (with_leftover,) = node.execute(sigmas, 1, 3, "enable")
        (full_denoise,) = node.execute(sigmas, 1, 3, "disable")

        self.assertTrue(torch.equal(with_leftover, torch.tensor([0.7, 0.5, 0.3], dtype=torch.float32)))
        self.assertTrue(torch.equal(full_denoise, torch.tensor([0.7, 0.5, 0.0], dtype=torch.float32)))

    def test_sigmas_step_range_invalid_window_raises(self) -> None:
        node = CEPSigmasStepRange()
        sigmas = torch.tensor([0.9, 0.7, 0.5, 0.3, 0.0], dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "end_at_step > start_at_step"):
            node.execute(sigmas, 2, 2, "enable")

    def test_turbo_sigma_window_returns_one_step_pair(self) -> None:
        node = CEPSDXLTurboSigmaWindow()
        (window,) = node.execute(self.model, 3, 0.8, 1)
        expected = _sigmas_from_sdxl_turbo(self.model, 3, 0.8)[1:3]
        self.assertTrue(torch.equal(window, expected))

    def test_mask_invert(self) -> None:
        node = CEPMaskInvert()
        (inverted,) = node.execute(self.mask)
        self.assertTrue(torch.equal(inverted, 1.0 - self.mask))

    def test_mask_threshold(self) -> None:
        node = CEPMaskThreshold()
        (thresholded,) = node.execute(self.mask, 0.5)
        expected = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
        self.assertTrue(torch.equal(thresholded, expected))

    def test_set_and_clear_latent_noise_mask(self) -> None:
        set_node = CEPLatentSetNoiseMask()
        clear_node = CEPLatentClearNoiseMask()

        (with_mask,) = set_node.execute(self.latent, self.mask)
        self.assertTrue(torch.equal(with_mask["noise_mask"], self.mask))

        (cleared,) = clear_node.execute(with_mask)
        self.assertNotIn("noise_mask", cleared)


class TestCEPImageOutput(unittest.TestCase):
    def test_emit_returns_data_urls(self) -> None:
        node = CEPImageOutput()
        image = torch.zeros((1, 2, 2, 3), dtype=torch.float32)

        result = node.emit(image)

        self.assertIn("ui", result)
        self.assertIn("images", result["ui"])
        self.assertEqual(len(result["ui"]["images"]), 1)
        self.assertTrue(result["ui"]["images"][0].startswith("data:image/webp;base64,"))
        self.assertNotIn("images", result)
        self.assertNotIn("result", result)


if __name__ == "__main__":
    unittest.main()
