import logging

logger = logging.getLogger("SmartLoRA.FluxBlockWeight")

NUM_FLUX_DOUBLE_BLOCKS = 8
NUM_FLUX_SINGLE_BLOCKS = 24

FLUX_BLOCK_PRESETS = {
    "all_enabled": {
        "img_attn": 1.0, "img_mlp": 1.0,
        "txt_attn": 1.0, "txt_mlp": 1.0,
        "single_linear": 1.0,
    },
    "character_detail": {
        "img_attn": 1.0, "img_mlp": 1.0,
        "txt_attn": 0.0, "txt_mlp": 0.0,
        "single_linear": 0.7,
    },
    "no_style_leak": {
        "img_attn": 1.0, "img_mlp": 0.8,
        "txt_attn": 0.0, "txt_mlp": 0.0,
        "single_linear": 0.5,
    },
    "face_focused": {
        "img_attn": 1.0, "img_mlp": 1.0,
        "txt_attn": 0.3, "txt_mlp": 0.3,
        "single_linear": 0.6,
    },
    "style_transfer": {
        "img_attn": 0.2, "img_mlp": 0.3,
        "txt_attn": 1.0, "txt_mlp": 1.0,
        "single_linear": 0.5,
    },
    "double_only": {
        "img_attn": 1.0, "img_mlp": 1.0,
        "txt_attn": 1.0, "txt_mlp": 1.0,
        "single_linear": 0.0,
    },
    "single_only": {
        "img_attn": 0.0, "img_mlp": 0.0,
        "txt_attn": 0.0, "txt_mlp": 0.0,
        "single_linear": 1.0,
    },
    "img_only": {
        "img_attn": 1.0, "img_mlp": 1.0,
        "txt_attn": 0.0, "txt_mlp": 0.0,
        "single_linear": 0.0,
    },
    "txt_only": {
        "img_attn": 0.0, "img_mlp": 0.0,
        "txt_attn": 1.0, "txt_mlp": 1.0,
        "single_linear": 0.0,
    },
    "custom": None,
}

_DEFAULT_DOUBLE_VECTOR = ",".join(["1.0"] * NUM_FLUX_DOUBLE_BLOCKS)
_DEFAULT_SINGLE_VECTOR = ",".join(["1.0"] * NUM_FLUX_SINGLE_BLOCKS)


def _parse_vector(text, expected_len):
    try:
        vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    except ValueError:
        vals = [1.0] * expected_len
    if len(vals) < expected_len:
        vals.extend([1.0] * (expected_len - len(vals)))
    return vals[:expected_len]


class FluxLoraBlockWeight:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(FLUX_BLOCK_PRESETS.keys()), {
                    "default": "all_enabled",
                }),
                "img_attn": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "img_mlp": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "txt_attn": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "txt_mlp": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "single_linear": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "double_block_vector": ("STRING", {
                    "default": _DEFAULT_DOUBLE_VECTOR,
                    "multiline": True,
                }),
                "single_block_vector": ("STRING", {
                    "default": _DEFAULT_SINGLE_VECTOR,
                    "multiline": True,
                }),
            },
        }

    RETURN_TYPES = ("FLUX_BLOCK_WEIGHTS",)
    RETURN_NAMES = ("block_weights",)
    FUNCTION = "configure"
    CATEGORY = "Smart LoRA"

    def configure(
        self, preset, img_attn, img_mlp, txt_attn, txt_mlp,
        single_linear, double_block_vector, single_block_vector,
    ):
        if preset != "custom" and preset in FLUX_BLOCK_PRESETS:
            lw = FLUX_BLOCK_PRESETS[preset].copy()
        else:
            lw = {
                "img_attn": img_attn, "img_mlp": img_mlp,
                "txt_attn": txt_attn, "txt_mlp": txt_mlp,
                "single_linear": single_linear,
            }

        dbv = _parse_vector(double_block_vector, NUM_FLUX_DOUBLE_BLOCKS)
        sbv = _parse_vector(single_block_vector, NUM_FLUX_SINGLE_BLOCKS)

        return ({
            "layer_weights": lw,
            "double_block_weights": dbv,
            "single_block_weights": sbv,
        },)
