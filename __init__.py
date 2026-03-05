from .nodes import (
    CEPImageToMask,
    CEPLatentClearNoiseMask,
    CEPLatentSetNoiseMask,
    CEPMaskInvert,
    CEPMaskThreshold,
    CEPNextSeed,
    CEPSamplerCustomAdvanced,
    CEPSDXLTurboRegionalSampler,
    CEPSDXLTurboScheduler,
    CEPSDXLTurboSigmaWindow,
    CEPSigmasStepRange,
    CEPRootSeed,
    CEPImageOutput,
)

NODE_CLASS_MAPPINGS = {
    "CEPSamplerCustomAdvanced": CEPSamplerCustomAdvanced,
    "CEPSigmasStepRange": CEPSigmasStepRange,
    "CEPRootSeed": CEPRootSeed,
    "CEPNextSeed": CEPNextSeed,
    "CEPSDXLTurboScheduler": CEPSDXLTurboScheduler,
    "CEPSDXLTurboSigmaWindow": CEPSDXLTurboSigmaWindow,
    "CEPSDXLTurboRegionalSampler": CEPSDXLTurboRegionalSampler,
    "CEPMaskInvert": CEPMaskInvert,
    "CEPMaskThreshold": CEPMaskThreshold,
    "CEPImageToMask": CEPImageToMask,
    "CEPLatentSetNoiseMask": CEPLatentSetNoiseMask,
    "CEPLatentClearNoiseMask": CEPLatentClearNoiseMask,
    "CEPImageOutput": CEPImageOutput,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CEPSamplerCustomAdvanced": "CEP: Sampler Custom Advanced",
    "CEPSigmasStepRange": "CEP: Sigmas Step Range",
    "CEPRootSeed": "CEP: Root Seed",
    "CEPNextSeed": "CEP: Next Seed",
    "CEPSDXLTurboScheduler": "CEP: SDXL Turbo Scheduler",
    "CEPSDXLTurboSigmaWindow": "CEP: SDXL Turbo Sigma Window",
    "CEPSDXLTurboRegionalSampler": "CEP: SDXL Turbo Regional Sampler",
    "CEPMaskInvert": "CEP: Mask Invert",
    "CEPMaskThreshold": "CEP: Mask Threshold",
    "CEPImageToMask": "CEP: Image To Mask",
    "CEPLatentSetNoiseMask": "CEP: Latent Set Noise Mask",
    "CEPLatentClearNoiseMask": "CEP: Latent Clear Noise Mask",
    "CEPImageOutput": "CEP: Image Output",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
