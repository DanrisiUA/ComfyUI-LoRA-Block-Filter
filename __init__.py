from .block_weight import AnimaLoraBlockWeight
from .anima_lora_filter import AnimaLoraFilter
from .flux_block_weight import FluxLoraBlockWeight
from .flux_lora_filter import FluxLoraFilter
from . import anima_patch

anima_patch.apply()

NODE_CLASS_MAPPINGS = {
    "AnimaLoraBlockWeight": AnimaLoraBlockWeight,
    "AnimaLoraFilter": AnimaLoraFilter,
    "FluxLoraBlockWeight": FluxLoraBlockWeight,
    "FluxLoraFilter": FluxLoraFilter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimaLoraBlockWeight": "Anima LoRA Block Weight",
    "AnimaLoraFilter": "Anima LoRA Filter (Blocks)",
    "FluxLoraBlockWeight": "Flux LoRA Block Weight",
    "FluxLoraFilter": "Flux LoRA Filter (Blocks)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
