from __future__ import annotations

import base64
from io import BytesIO
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from comfy import nested_tensor


def _tensor_images_to_data_urls(images: torch.Tensor) -> List[str]:
    results: List[str] = []
    if images.dim() != 4:
        raise ValueError("images must be an IMAGE tensor with shape [N, H, W, C]")

    for image in images:
        output_array = np.clip((image.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        result_image = Image.fromarray(output_array)
        output_buffer = BytesIO()
        result_image.save(output_buffer, format="PNG")
        encoded = base64.b64encode(output_buffer.getvalue()).decode("ascii")
        results.append(f"data:image/png;base64,{encoded}")

    return results


def _flatten_image_tensor(images: torch.Tensor) -> torch.Tensor:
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


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


class CEPRegionalDenoiseLatent:
    """
    Apply different denoise intensity by region using a background mask.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "latent": ("LATENT",),
                "background_mask": ("MASK",),
                "foreground_denoise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                "background_denoise": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 2**63 - 1}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "apply"
    CATEGORY = "car-engine-pet"

    def apply(
        self,
        latent: Dict[str, Any],
        background_mask: torch.Tensor,
        foreground_denoise: float,
        background_denoise: float,
        seed: int,
    ) -> Tuple[Dict[str, Any]]:
        if not isinstance(latent, dict):
            raise ValueError("latent must be a LATENT dictionary")
        if "samples" not in latent:
            raise ValueError("LATENT input must include 'samples'")

        samples = latent["samples"]
        if not isinstance(samples, torch.Tensor) and not getattr(samples, "is_nested", False):
            raise ValueError("LATENT 'samples' must be a tensor")
        if getattr(samples, "is_nested", False):
            if not hasattr(samples, "unbind"):
                raise ValueError("LATENT 'samples' must expose unbind() when nested")
        else:
            if len(samples.shape) == 5:
                samples = samples.reshape(-1, samples.shape[-3], samples.shape[-2], samples.shape[-1])

        if not isinstance(background_mask, torch.Tensor) and not getattr(background_mask, "is_nested", False):
            raise ValueError("background_mask must be a MASK tensor")

        if getattr(samples, "is_nested", False):
            tensors = samples.unbind()
        else:
            tensors = [samples]

        if getattr(background_mask, "is_nested", False):
            mask_tensors = background_mask.unbind()
            if len(mask_tensors) != len(tensors):
                raise ValueError(
                    "MASK batch must match LATENT batch when both are nested. "
                    "Expected one mask per nested latent tensor."
                )
        else:
            mask_tensors = [background_mask] * len(tensors)

        fg = _clamp(float(foreground_denoise), 0.0, 1.0)
        bg = _clamp(float(background_denoise), 0.0, 1.0)

        gen = None
        if int(seed) >= 0:
            gen = torch.Generator(device=tensors[0].device)
            gen.manual_seed(int(seed))

        out_tensors = []
        for tensor, local_mask in zip(tensors, mask_tensors):
            if tensor.ndim != 4:
                raise ValueError(
                    "LATENT 'samples' must be a 4D tensor after normalization "
                    "(expected [B, C, H, W] or [B, H, W, C])"
                )

            if tensor.shape[1] == 4:
                b, _, h, w = tensor.shape
                channel_last = False
            elif tensor.shape[-1] == 4:
                b, h, w, _ = tensor.shape
                channel_last = True
            else:
                raise ValueError("Unsupported latent channel layout. Expected channel count 4.")

            if local_mask.ndim == 2:
                mask = local_mask[None, :, :]
            elif local_mask.ndim == 3:
                mask = local_mask
            elif local_mask.ndim == 4:
                if local_mask.shape[1] == 1:
                    mask = local_mask[:, 0, :, :]
                elif local_mask.shape[3] == 1:
                    mask = local_mask[:, :, :, 0]
                else:
                    raise ValueError("MASK shape must be [B,H,W] or singleton-channel variant")
            else:
                raise ValueError("MASK must be 2D, 3D, or singleton-channel 4D tensor")

            if mask.shape[0] == 1 and b > 1:
                mask = mask.repeat(b, 1, 1)
            elif mask.shape[0] != b and b != 1:
                raise ValueError("MASK batch must match LATENT batch or be single")

            if b == 1 and mask.shape[0] != 1:
                mask = mask[:1]

            mask = mask.to(device=tensor.device, dtype=tensor.dtype)
            if mask.shape != (b, h, w):
                mask = F.interpolate(mask[:, None, :, :], size=(h, w), mode="bilinear", align_corners=False)[:, 0, :, :]
            mask = torch.clamp(mask, 0.0, 1.0)

            alpha = torch.clamp((mask * bg) + ((1.0 - mask) * fg), 0.0, 1.0)
            if int(seed) >= 0:
                noise = torch.randn(tensor.shape, generator=gen, device=tensor.device, dtype=tensor.dtype)
            else:
                noise = torch.randn_like(tensor)

            if channel_last:
                alpha = alpha[:, :, :, None]
            else:
                alpha = alpha[:, None, :, :]

            out_tensors.append(torch.lerp(tensor, noise, alpha))

        out_samples = nested_tensor.NestedTensor(out_tensors) if getattr(samples, "is_nested", False) else out_tensors[0]
        out = dict(latent)
        out["samples"] = out_samples
        return (out,)


class CEPImageOutput:
    """
    Emit IMAGE payloads as in-memory UI output.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "emit"
    OUTPUT_NODE = True
    CATEGORY = "car-engine-pet"

    def emit(
        self,
        images: torch.Tensor,
    ) -> Dict[str, Any]:
        images = _flatten_image_tensor(images)

        data_urls = _tensor_images_to_data_urls(images)
        results: List[Dict[str, str]] = [
            {"type": "url", "data": data_url} for data_url in data_urls
        ]

        return {
            "images": results,
            "result": results,
            "ui": {"images": results},
        }
