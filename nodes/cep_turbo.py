from __future__ import annotations

from typing import Any, Dict

from .cep_common import (
    clamp_scalar,
    normalize_latent,
    normalize_mask,
    sample_with_mask,
    sigma_window,
    sigmas_from_sdxl_turbo,
    validate_stepwise_sampler_compatibility,
)


class CEPSDXLTurboScheduler:
    """
    ComfyUI-compatible SDXL turbo scheduler exposed as a custom node.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "steps": ("INT", {"default": 1, "min": 1, "max": 10}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, model, steps: int, denoise: float):
        sigmas = sigmas_from_sdxl_turbo(model, steps, denoise)
        return (sigmas,)


class CEPSDXLTurboSigmaWindow:
    """
    Return the sigma pair for one SDXL Turbo step index.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "steps": ("INT", {"default": 1, "min": 1, "max": 10}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
                "step_index": ("INT", {"default": 0, "min": 0, "max": 9}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, model, steps: int, denoise: float, step_index: int):
        all_sigmas = sigmas_from_sdxl_turbo(model, steps, denoise)
        window = sigma_window(all_sigmas, int(step_index))
        return (window,)


class CEPSDXLTurboRegionalSampler:
    """
    Run alternating SDXL turbo inpaint passes:
    - background pass at denoise=1.0
    - foreground pass at user denoise
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "add_noise": ("BOOLEAN", {"default": True}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "sampler": ("SAMPLER",),
                "latent_image": ("LATENT",),
                "background_mask": ("MASK",),
                "steps": ("INT", {"default": 1, "min": 1, "max": 10}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("output",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(
        self,
        model,
        add_noise: bool,
        noise_seed: int,
        cfg: float,
        positive,
        negative,
        sampler,
        latent_image: Dict[str, Any],
        background_mask,
        steps: int,
        denoise: float,
    ):
        total_cycles = max(1, int(steps))
        foreground_denoise = clamp_scalar(float(denoise), 0.0, 1.0)
        seed = int(noise_seed)
        cfg_value = float(cfg)
        validate_stepwise_sampler_compatibility(sampler, "CEPSDXLTurboRegionalSampler")

        background_mask_tensor = normalize_mask(background_mask)
        foreground_mask_tensor = 1.0 - background_mask_tensor

        working_latent = normalize_latent(model, latent_image)
        background_sigmas_all = sigmas_from_sdxl_turbo(model, total_cycles, 1.0)
        foreground_sigmas_all = sigmas_from_sdxl_turbo(model, total_cycles, foreground_denoise)

        for cycle in range(total_cycles):
            inject_noise = bool(add_noise) and cycle == 0
            background_sigmas = sigma_window(background_sigmas_all, cycle)
            background_seed = seed + (cycle * 2)
            background_samples = sample_with_mask(
                model=model,
                add_noise=inject_noise,
                noise_seed=background_seed,
                cfg=cfg_value,
                positive=positive,
                negative=negative,
                sampler=sampler,
                sigmas=background_sigmas,
                latent=working_latent,
                noise_mask=background_mask_tensor,
            )
            working_latent = working_latent.copy()
            working_latent["samples"] = background_samples

            foreground_sigmas = sigma_window(foreground_sigmas_all, cycle)
            foreground_seed = background_seed + 1
            foreground_samples = sample_with_mask(
                model=model,
                add_noise=False,
                noise_seed=foreground_seed,
                cfg=cfg_value,
                positive=positive,
                negative=negative,
                sampler=sampler,
                sigmas=foreground_sigmas,
                latent=working_latent,
                noise_mask=foreground_mask_tensor,
            )
            working_latent = working_latent.copy()
            working_latent["samples"] = foreground_samples

        output = working_latent.copy()
        output.pop("downscale_ratio_spacial", None)
        return (output,)
