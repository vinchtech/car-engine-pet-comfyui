from .nodes import CEPRegionalDenoiseLatent, CEPImageOutput

NODE_CLASS_MAPPINGS = {
    "CEPRegionalDenoiseLatent": CEPRegionalDenoiseLatent,
    "CEPImageOutput": CEPImageOutput,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CEPRegionalDenoiseLatent": "CEP: Regional Denoise Latent",
    "CEPImageOutput": "CEP: Image Output",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
