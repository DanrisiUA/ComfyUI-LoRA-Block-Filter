import logging

logger = logging.getLogger("SmartLoRA.BlockWeight")

NUM_ANIMA_BLOCKS = 28

ANIMA_BLOCK_PRESETS = {
    "all_enabled": {
        "self_attn": 1.0,
        "cross_attn": 1.0,
        "mlp": 1.0,
        "adaln_self_attn": 1.0,
        "adaln_cross_attn": 1.0,
        "adaln_mlp": 1.0,
    },
    "character_detail": {
        "self_attn": 1.0,
        "cross_attn": 0.0,
        "mlp": 1.0,
        "adaln_self_attn": 0.8,
        "adaln_cross_attn": 0.0,
        "adaln_mlp": 0.8,
    },
    "no_style_leak": {
        "self_attn": 1.0,
        "cross_attn": 0.0,
        "mlp": 0.8,
        "adaln_self_attn": 0.5,
        "adaln_cross_attn": 0.0,
        "adaln_mlp": 0.5,
    },
    "face_focused": {
        "self_attn": 1.0,
        "cross_attn": 0.3,
        "mlp": 1.0,
        "adaln_self_attn": 0.6,
        "adaln_cross_attn": 0.1,
        "adaln_mlp": 0.6,
    },
    "style_transfer": {
        "self_attn": 0.2,
        "cross_attn": 1.0,
        "mlp": 0.3,
        "adaln_self_attn": 0.2,
        "adaln_cross_attn": 1.0,
        "adaln_mlp": 0.3,
    },
    "attn_only": {
        "self_attn": 1.0,
        "cross_attn": 1.0,
        "mlp": 0.0,
        "adaln_self_attn": 0.0,
        "adaln_cross_attn": 0.0,
        "adaln_mlp": 0.0,
    },
    "mlp_only": {
        "self_attn": 0.0,
        "cross_attn": 0.0,
        "mlp": 1.0,
        "adaln_self_attn": 0.0,
        "adaln_cross_attn": 0.0,
        "adaln_mlp": 1.0,
    },
    "custom": None,
}

_DEFAULT_BLOCK_VECTOR = ",".join(["1.0"] * NUM_ANIMA_BLOCKS)


class AnimaLoraBlockWeight:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(ANIMA_BLOCK_PRESETS.keys()), {
                    "default": "all_enabled",
                }),
                "self_attn": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "cross_attn": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "mlp": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "adaln_self_attn": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "adaln_cross_attn": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "adaln_mlp": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                }),
                "block_vector": ("STRING", {
                    "default": _DEFAULT_BLOCK_VECTOR,
                    "multiline": True,
                }),
            },
        }

    RETURN_TYPES = ("ANIMA_BLOCK_WEIGHTS",)
    RETURN_NAMES = ("block_weights",)
    FUNCTION = "configure"
    CATEGORY = "Smart LoRA"

    def configure(
        self, preset, self_attn, cross_attn, mlp,
        adaln_self_attn, adaln_cross_attn, adaln_mlp, block_vector,
    ):
        if preset != "custom" and preset in ANIMA_BLOCK_PRESETS:
            layer_weights = ANIMA_BLOCK_PRESETS[preset].copy()
        else:
            layer_weights = {
                "self_attn": self_attn,
                "cross_attn": cross_attn,
                "mlp": mlp,
                "adaln_self_attn": adaln_self_attn,
                "adaln_cross_attn": adaln_cross_attn,
                "adaln_mlp": adaln_mlp,
            }

        try:
            parts = [p.strip() for p in block_vector.split(",") if p.strip()]
            bw = [float(p) for p in parts]
        except ValueError:
            bw = [1.0] * NUM_ANIMA_BLOCKS

        if len(bw) < NUM_ANIMA_BLOCKS:
            bw.extend([1.0] * (NUM_ANIMA_BLOCKS - len(bw)))
        bw = bw[:NUM_ANIMA_BLOCKS]

        return ({
            "layer_weights": layer_weights,
            "block_weights": bw,
        },)
