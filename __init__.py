from .nodes import (
    CEPDebug,
    CEPItemMask,
    CEPCanvasDecode,
    CEPCanvasExtractBatch,
    CEPBatchMaskToImage,
    CEPItemMeta,
    CEPPromptCompose,
    CEPRenderCanvas,
    CarEnginePetPipeline,
    CEPInspectModels,
)

NODE_CLASS_MAPPINGS = {
    "CarEnginePetPipeline": CarEnginePetPipeline,
    "CEPCanvasDecode": CEPCanvasDecode,
    "CEPCanvasExtractBatch": CEPCanvasExtractBatch,
    "CEPBatchMaskToImage": CEPBatchMaskToImage,
    "CEPItemMeta": CEPItemMeta,
    "CEPRenderCanvas": CEPRenderCanvas,
    "CEPItemMask": CEPItemMask,
    "CEPPromptCompose": CEPPromptCompose,
    "CEPDebug": CEPDebug,
    "CEPInspectModels": CEPInspectModels,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CarEnginePetPipeline": "Car Engine Pet Pipeline (Draft)",
    "CEPCanvasDecode": "CEP: Canvas Decode (Stub)",
    "CEPCanvasExtractBatch": "CEP: Canvas Extract (Batch)",
    "CEPBatchMaskToImage": "CEP: Batch Mask To Image",
    "CEPItemMeta": "CEP: Item Meta",
    "CEPRenderCanvas": "CEP: Render Canvas (Stub)",
    "CEPItemMask": "CEP: Item Mask (Stub)",
    "CEPPromptCompose": "CEP: Prompt Compose (Stub)",
    "CEPDebug": "CEP: Debug (Stub)",
    "CEPInspectModels": "CEP: Inspect Models",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
