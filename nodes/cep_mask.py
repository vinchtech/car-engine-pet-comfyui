from __future__ import annotations

from typing import Any, Dict

import torch

from .cep_common import normalize_mask


class CEPMaskInvert:
    """
    Invert a MASK tensor: out = 1 - mask.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, mask):
        normalized = normalize_mask(mask)
        return (1.0 - normalized,)


class CEPImageToMask:
    """
    Convert IMAGE tensor channels into a MASK tensor.
    This avoids relying on alpha-only MASK outputs from image loaders.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "channel": (["red", "green", "blue"],),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, image, channel: str):
        if getattr(image, "is_nested", False):
            raise ValueError("Nested IMAGE payloads are not supported.")
        if not isinstance(image, torch.Tensor):
            raise ValueError("image must be an IMAGE tensor.")
        if image.ndim != 4 or image.shape[-1] < 3:
            raise ValueError("image must have shape [N, H, W, C] with at least 3 channels.")

        channel_index = {"red": 0, "green": 1, "blue": 2}[str(channel)]
        mask = image[..., channel_index]
        return (torch.clamp(mask.to(dtype=torch.float32), 0.0, 1.0),)


class CEPLatentSetNoiseMask:
    """
    Attach a MASK as latent noise_mask.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "latent_image": ("LATENT",),
                "noise_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent_image",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, latent_image: Dict[str, Any], noise_mask):
        if not isinstance(latent_image, dict):
            raise ValueError("latent_image must be a LATENT dictionary.")

        out = latent_image.copy()
        out["noise_mask"] = normalize_mask(noise_mask)
        return (out,)


class CEPLatentClearNoiseMask:
    """
    Remove latent noise_mask if present.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "latent_image": ("LATENT",),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent_image",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, latent_image: Dict[str, Any]):
        if not isinstance(latent_image, dict):
            raise ValueError("latent_image must be a LATENT dictionary.")

        out = latent_image.copy()
        out.pop("noise_mask", None)
        return (out,)


class CEPMaskThreshold:
    """
    Binarize a MASK tensor by threshold.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mask": ("MASK",),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, mask, threshold: float):
        normalized = normalize_mask(mask)
        cutoff = float(max(0.0, min(1.0, threshold)))
        binary = (normalized >= cutoff).to(dtype=torch.float32)
        return (binary,)
