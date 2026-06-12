from .block_weight import AnimaLoraBlockWeight
from .anima_lora_filter import AnimaLoraFilter
from .flux_block_weight import FluxLoraBlockWeight
from .flux_lora_filter import FluxLoraFilter
from .ideogram4_block_weight import Ideogram4LoraBlockWeight
from .ideogram4_lora_filter import Ideogram4LoraFilter
from . import anima_patch

anima_patch.apply()

NODE_CLASS_MAPPINGS = {
    "AnimaLoraBlockWeight": AnimaLoraBlockWeight,
    "AnimaLoraFilter": AnimaLoraFilter,
    "FluxLoraBlockWeight": FluxLoraBlockWeight,
    "FluxLoraFilter": FluxLoraFilter,
    "Ideogram4LoraBlockWeight": Ideogram4LoraBlockWeight,
    "Ideogram4LoraFilter": Ideogram4LoraFilter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimaLoraBlockWeight": "Anima LoRA Block Weight",
    "AnimaLoraFilter": "Anima LoRA Filter (Blocks)",
    "FluxLoraBlockWeight": "Flux LoRA Block Weight",
    "FluxLoraFilter": "Flux LoRA Filter (Blocks)",
    "Ideogram4LoraBlockWeight": "Ideogram4 LoRA Block Weight",
    "Ideogram4LoraFilter": "Ideogram4 LoRA Filter (Blocks)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
