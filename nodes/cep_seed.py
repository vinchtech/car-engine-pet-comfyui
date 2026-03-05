from __future__ import annotations

from typing import Any, Dict


SEED_MAX = 0xFFFFFFFFFFFFFFFF


class CEPRootSeed:
    """
    Pure helper node that emits the provided root seed value.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "seed": ("INT", {"default": 0, "min": 0, "max": SEED_MAX}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, seed: int):
        value = max(0, min(int(seed), SEED_MAX))
        return (value,)


class CEPNextSeed:
    """
    Pure helper node that deterministically increments an input seed by one.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "seed": ("INT", {"default": 0, "min": 0, "max": SEED_MAX}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)
    FUNCTION = "execute"
    CATEGORY = "car-engine-pet"

    def execute(self, seed: int):
        value = max(0, min(int(seed), SEED_MAX))
        if value >= SEED_MAX:
            return (SEED_MAX,)
        return (value + 1,)
