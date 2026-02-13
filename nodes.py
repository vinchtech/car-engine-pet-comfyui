from __future__ import annotations

import json
from typing import Any, Dict, Tuple


class CarEnginePetPipeline:
    """
    Draft node placeholder.

    The goal is to consolidate complex "canvas -> controls -> chains" logic into
    code (not UI spaghetti) and expose a single stable node interface.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas_json": ("STRING", {"multiline": True, "default": "{}"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 50.0}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("debug_json",)
    FUNCTION = "run"
    CATEGORY = "car-engine-pet"

    def run(
        self,
        canvas_json: str,
        prompt: str,
        negative_prompt: str,
        seed: int,
        steps: int,
        cfg: float,
    ) -> Tuple[str]:
        try:
            canvas_payload = json.loads(canvas_json) if canvas_json else {}
        except Exception as exc:
            raise ValueError(f"Invalid canvas_json: {exc}") from exc

        if canvas_payload is not None and not isinstance(canvas_payload, dict):
            raise ValueError("canvas_json must decode to an object")

        debug: Dict[str, Any] = {
            "ok": True,
            "received": {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
            },
            "canvas_keys": sorted(canvas_payload.keys()),
        }

        return (json.dumps(debug, indent=2),)


NODE_CLASS_MAPPINGS = {
    "CarEnginePetPipeline": CarEnginePetPipeline,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CarEnginePetPipeline": "Car Engine Pet Pipeline (Draft)",
}

