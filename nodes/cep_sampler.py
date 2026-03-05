from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F

from .cep_common import (
    normalize_latent,
    normalize_mask,
    prepare_noise,
    sample_with_mask,
    slice_sigmas_for_step_range,
    validate_stepwise_sampler_compatibility,
)

CHAIN_SAMPLED_KEY = "_cep_chain_sampled"


def _normalize_mask_to_latent_spatial(
    noise_mask: torch.Tensor,
    latent_samples: torch.Tensor,
) -> torch.Tensor:
    if noise_mask.ndim == 2:
        mask = noise_mask.unsqueeze(0).unsqueeze(0)
    elif noise_mask.ndim == 3:
        mask = noise_mask.unsqueeze(1)
    elif noise_mask.ndim == 4:
        if noise_mask.shape[1] != 1:
            raise ValueError("4D MASK tensors must have a singleton channel dimension.")
        mask = noise_mask
    else:
        raise ValueError("noise_mask must have shape [H, W], [B, H, W], or [B, 1, H, W].")

    mask = torch.clamp(mask.to(dtype=latent_samples.dtype, device=latent_samples.device), 0.0, 1.0)
    if mask.shape[0] == 1 and latent_samples.shape[0] > 1:
        mask = mask.expand(latent_samples.shape[0], -1, -1, -1)
    if mask.shape[0] != latent_samples.shape[0]:
        raise ValueError("noise_mask batch size must match latent batch size or be 1.")
    if mask.shape[-2:] != latent_samples.shape[-2:]:
        mask = F.interpolate(mask, size=latent_samples.shape[-2:], mode="bilinear", align_corners=False)

    return mask


def _apply_masked_noise_perturbation(
    latent_samples: torch.Tensor,
    noise: torch.Tensor,
    noise_mask: torch.Tensor | None,
) -> torch.Tensor:
    if noise_mask is None:
        return latent_samples + noise

    mask = _normalize_mask_to_latent_spatial(noise_mask, latent_samples)

    return latent_samples + (noise * mask)


class CEPSamplerCustomAdvanced:
    """
    SamplerCustom-compatible node using explicit SIGMAS input.
    Step window selection is handled upstream by CEPSigmasStepRange.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "noise_mode": (["enable", "disable"],),
                "background_noise_mode": (["disable", "per_step_masked"],),
                "noise_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT",),
            },
            "optional": {
                "background_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("output",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(
        self,
        model,
        noise_mode,
        background_noise_mode,
        noise_strength: float,
        noise_seed: int,
        cfg: float,
        positive,
        negative,
        sampler,
        sigmas: torch.Tensor,
        latent_image: Dict[str, Any],
        background_mask: torch.Tensor | None = None,
    ):
        validate_stepwise_sampler_compatibility(sampler, "CEPSamplerCustomAdvanced")
        working_latent = normalize_latent(model, latent_image)
        noise_mask = working_latent.get("noise_mask", None)
        continuation_chain = bool(working_latent.get(CHAIN_SAMPLED_KEY, False))
        effective_noise_mask = noise_mask

        sample_latent = working_latent
        add_noise = noise_mode != "disable"
        if background_noise_mode == "per_step_masked":
            if background_mask is None:
                raise ValueError(
                    "CEPSamplerCustomAdvanced requires background_mask when "
                    "background_noise_mode='per_step_masked'."
                )

            background_mask_3d = normalize_mask(background_mask)
            background_mask_4d = _normalize_mask_to_latent_spatial(background_mask_3d, working_latent["samples"])
            background_mask_3d_resized = background_mask_4d[:, 0, :, :]
            prepared_noise = prepare_noise(
                working_latent,
                add_noise=True,
                seed=int(noise_seed),
                noise_strength=float(noise_strength),
            )
            if getattr(prepared_noise, "is_nested", False):
                raise ValueError("Nested LATENT tensors are not supported in per_step_masked mode.")
            perturbed_latent = working_latent.copy()
            perturbed_latent["samples"] = _apply_masked_noise_perturbation(
                latent_samples=working_latent["samples"],
                noise=prepared_noise,
                noise_mask=background_mask_4d,
            )
            sample_latent = perturbed_latent
            add_noise = False
            # Per-step background mode re-noises and samples the background region only.
            effective_noise_mask = background_mask_3d_resized
        elif add_noise and continuation_chain:
            # In chained one-step execution, full add_noise would reinitialize the step and
            # collapse to static. Continue from the current latent and perturb masked regions.
            prepared_noise = prepare_noise(
                working_latent,
                add_noise=True,
                seed=int(noise_seed),
                noise_strength=float(noise_strength),
            )
            if getattr(prepared_noise, "is_nested", False):
                raise ValueError("Nested LATENT tensors are not supported in continuation perturbation mode.")
            perturbed_latent = working_latent.copy()
            perturbed_latent["samples"] = _apply_masked_noise_perturbation(
                latent_samples=working_latent["samples"],
                noise=prepared_noise,
                noise_mask=noise_mask,
            )
            sample_latent = perturbed_latent
            add_noise = False

        sampled = sample_with_mask(
            model=model,
            add_noise=add_noise,
            noise_strength=float(noise_strength),
            noise_seed=int(noise_seed),
            cfg=float(cfg),
            positive=positive,
            negative=negative,
            sampler=sampler,
            sigmas=sigmas,
            latent=sample_latent,
            noise_mask=effective_noise_mask,
        )
        output = sample_latent.copy()
        output.pop("downscale_ratio_spacial", None)
        output["samples"] = sampled
        output[CHAIN_SAMPLED_KEY] = True
        return (output,)


class CEPSigmasStepRange:
    """
    Slice a SIGMAS tensor using KSamplerAdvanced-style start/end controls.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "sigmas": ("SIGMAS",),
                "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                "return_with_leftover_noise": (["disable", "enable"],),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, sigmas: torch.Tensor, start_at_step: int, end_at_step: int, return_with_leftover_noise):
        force_full_denoise = return_with_leftover_noise != "enable"
        sliced = slice_sigmas_for_step_range(
            sigmas=sigmas,
            start_at_step=start_at_step,
            end_at_step=end_at_step,
            force_full_denoise=force_full_denoise,
        )
        return (sliced,)
