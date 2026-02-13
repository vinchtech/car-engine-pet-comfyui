from .nodes import CarEnginePetPipeline

NODE_CLASS_MAPPINGS = {
    "CarEnginePetPipeline": CarEnginePetPipeline,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CarEnginePetPipeline": "Car Engine Pet Pipeline (Draft)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

