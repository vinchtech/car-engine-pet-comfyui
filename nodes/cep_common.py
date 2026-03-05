from __future__ import annotations

from io import BytesIO
from math import isfinite
from typing import Any, Dict, List
import base64

import comfy
import comfy.sample
import comfy.utils
import numpy as np
import torch
from PIL import Image

OUTPUT_DATA_URL_MIME_TYPE = "image/webp"
OUTPUT_DATA_URL_FORMAT = "WEBP"
OUTPUT_DATA_URL_QUALITY = 94
OUTPUT_DATA_URL_METHOD = 4


def tensor_images_to_data_urls(images: torch.Tensor) -> List[str]:
    results: List[str] = []
    if images.dim() != 4:
        raise ValueError("images must be an IMAGE tensor with shape [N, H, W, C]")

    for image in images:
        output_array = np.clip((image.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        result_image = Image.fromarray(output_array)
        output_buffer = BytesIO()
        result_image.save(
            output_buffer,
            format=OUTPUT_DATA_URL_FORMAT,
            quality=OUTPUT_DATA_URL_QUALITY,
            method=OUTPUT_DATA_URL_METHOD,
        )
        encoded = base64.b64encode(output_buffer.getvalue()).decode("ascii")
        results.append(f"data:{OUTPUT_DATA_URL_MIME_TYPE};base64,{encoded}")

    return results


def flatten_image_tensor(images: torch.Tensor) -> torch.Tensor:
    if getattr(images, "is_nested", False):
        image_tensors = images.unbind()
        if not image_tensors:
            raise ValueError("images is empty nested tensor")

        normalized: List[torch.Tensor] = []
        for image in image_tensors:
            if image.ndim == 3:
                normalized.append(image.unsqueeze(0))
            elif image.ndim == 4:
                normalized.append(image.reshape(-1, image.shape[-3], image.shape[-2], image.shape[-1]))
            else:
                raise ValueError("Nested IMAGE payload must contain 3D or 4D tensors")

        return torch.cat(normalized, dim=0)

    if not isinstance(images, torch.Tensor):
        raise ValueError("images must be an IMAGE tensor")

    if images.dim() == 5:
        return images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    if images.dim() == 4:
        return images
    raise ValueError("images must be an IMAGE tensor with shape [N, H, W, C]")


def clamp_scalar(x: float, lo: float, hi: float) -> float:
    if not isfinite(x):
        raise ValueError("expected a finite scalar value for clamp")

    return float(max(lo, min(hi, x)))


def sigmas_from_sdxl_turbo(model: Any, steps: int, denoise: float = 1.0) -> torch.Tensor:
    # Mirror ComfyUI's SDTurboScheduler behavior to keep sigma windows
    # aligned with built-in sampler expectations.
    steps = max(1, int(steps))
    denoise = clamp_scalar(float(denoise), 0.0, 1.0)
    all_timesteps = torch.flip(torch.arange(1, 11) * 100 - 1, (0,))

    model_sampling = model.get_model_object("model_sampling")
    if model_sampling is None:
        raise ValueError("MODEL input missing required model_sampling object.")

    start_step = 10 - int(10 * denoise)
    timesteps = all_timesteps[start_step : start_step + min(steps, all_timesteps.shape[0])]
    sigmas = model_sampling.sigma(timesteps)
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def normalize_latent(model: Any, latent: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(latent, dict):
        raise ValueError("latent_image must be a LATENT dictionary.")
    if "samples" not in latent:
        raise ValueError('latent_image must include "samples".')

    out = latent.copy()
    samples = latent["samples"]
    samples = comfy.sample.fix_empty_latent_channels(
        model,
        samples,
        latent.get("downscale_ratio_spacial", None),
    )
    out["samples"] = samples
    return out


def normalize_mask(mask: Any) -> torch.Tensor:
    if getattr(mask, "is_nested", False):
        raise ValueError("Nested MASK payloads are not supported.")
    if not isinstance(mask, torch.Tensor):
        raise ValueError("noise_mask must be a MASK tensor.")

    normalized = mask
    if normalized.ndim == 4:
        if normalized.shape[1] != 1:
            raise ValueError("4D MASK tensors must have a singleton channel dimension.")
        normalized = normalized[:, 0, :, :]
    elif normalized.ndim not in (2, 3):
        raise ValueError("noise_mask must have shape [H, W], [B, H, W], or [B, 1, H, W].")

    return torch.clamp(normalized.to(dtype=torch.float32), 0.0, 1.0)


def zeros_like_latent(latent_image: Any):
    if getattr(latent_image, "is_nested", False):
        tensors = latent_image.unbind()
        zeros: List[torch.Tensor] = []
        for tensor in tensors:
            zeros.append(torch.zeros(tensor.shape, dtype=tensor.dtype, layout=tensor.layout, device="cpu"))
        return comfy.nested_tensor.NestedTensor(zeros)

    return torch.zeros(latent_image.shape, dtype=latent_image.dtype, layout=latent_image.layout, device="cpu")


def prepare_noise(latent: Dict[str, Any], add_noise: bool, seed: int, noise_strength: float = 1.0):
    latent_image = latent["samples"]
    strength = clamp_scalar(float(noise_strength), 0.0, 1.0)
    if not add_noise or strength <= 0.0:
        return zeros_like_latent(latent_image)

    batch_inds = latent["batch_index"] if "batch_index" in latent else None
    noise = comfy.sample.prepare_noise(latent_image, int(seed), batch_inds)
    if strength >= 1.0:
        return noise

    if getattr(noise, "is_nested", False):
        tensors = noise.unbind()
        scaled = [tensor * strength for tensor in tensors]
        return comfy.nested_tensor.NestedTensor(scaled)
    return noise * strength


def validate_stepwise_sampler_compatibility(sampler: Any, node_name: str) -> None:
    sampler_function = getattr(sampler, "sampler_function", None)
    sampler_name = getattr(sampler_function, "__name__", "")
    if "ancestral" in str(sampler_name):
        raise ValueError(
            f"{node_name} does not support ancestral samplers in one-step window execution. "
            "Use a deterministic sampler such as 'euler'."
        )


def sample_with_mask(
    *,
    model: Any,
    add_noise: bool,
    noise_strength: float = 1.0,
    noise_seed: int,
    cfg: float,
    positive: Any,
    negative: Any,
    sampler: Any,
    sigmas: torch.Tensor,
    latent: Dict[str, Any],
    noise_mask: torch.Tensor | None,
):
    noise = prepare_noise(latent, add_noise, noise_seed, noise_strength)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    return comfy.sample.sample_custom(
        model,
        noise,
        cfg,
        sampler,
        sigmas,
        positive,
        negative,
        latent["samples"],
        noise_mask=noise_mask,
        callback=None,
        disable_pbar=disable_pbar,
        seed=noise_seed,
    )


def sigma_window(sigmas: torch.Tensor, step_index: int) -> torch.Tensor:
    if not isinstance(sigmas, torch.Tensor):
        raise ValueError("sigmas must be a tensor.")
    if sigmas.ndim != 1 or sigmas.shape[0] < 2:
        raise ValueError("sigmas must be a 1D tensor with at least 2 values.")
    if step_index < 0:
        raise ValueError("step_index must be >= 0.")

    if step_index >= sigmas.shape[0] - 1:
        raise ValueError("step_index is out of range for sigma window extraction.")

    return sigmas[step_index : step_index + 2]


def slice_sigmas_for_step_range(
    sigmas: torch.Tensor,
    start_at_step: int,
    end_at_step: int,
    force_full_denoise: bool,
) -> torch.Tensor:
    if not isinstance(sigmas, torch.Tensor):
        raise ValueError("sigmas must be a tensor.")
    if sigmas.ndim != 1 or sigmas.shape[0] < 2:
        raise ValueError("sigmas must be a 1D tensor with at least 2 values.")

    total_steps = sigmas.shape[0] - 1
    start = int(start_at_step)
    end = int(end_at_step)
    if start < 0 or end < 0:
        raise ValueError("start_at_step and end_at_step must be >= 0.")
    if start > total_steps or end > total_steps:
        raise ValueError(
            f"step range is out of bounds for sigmas: total_steps={total_steps}, "
            f"start_at_step={start}, end_at_step={end}."
        )
    if end <= start:
        raise ValueError(
            f"step range must satisfy end_at_step > start_at_step, got start_at_step={start}, "
            f"end_at_step={end}."
        )

    sliced = sigmas[start : end + 1].clone()
    if force_full_denoise and sliced.shape[0] > 0:
        sliced[-1] = 0.0
    return sliced
