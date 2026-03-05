from __future__ import annotations

from typing import Any, Dict

import torch

from .cep_common import flatten_image_tensor, tensor_images_to_data_urls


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

    def emit(self, images: torch.Tensor) -> Dict[str, Any]:
        images = flatten_image_tensor(images)
        data_urls = tensor_images_to_data_urls(images)
        return {
            "ui": {
                "images": data_urls,
            },
        }
