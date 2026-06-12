import logging

logger = logging.getLogger("SmartLoRA.Ideogram4BlockWeight")

NUM_IDEOGRAM4_BLOCKS = 34

IDEOGRAM4_BLOCK_PRESETS = {
    "all_enabled": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 1.0,
        "adaln": 1.0,
        "input_proj": 1.0,
        "llm_cond_proj": 1.0,
        "final_layer": 1.0,
    },
    "character_detail": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 1.0,
        "adaln": 0.5,
        "input_proj": 1.0,
        "llm_cond_proj": 0.0,
        "final_layer": 1.0,
    },
    "no_style_leak": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 0.7,
        "adaln": 0.3,
        "input_proj": 0.8,
        "llm_cond_proj": 0.0,
        "final_layer": 0.8,
    },
    "face_focused": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 1.0,
        "adaln": 0.4,
        "input_proj": 1.0,
        "llm_cond_proj": 0.3,
        "final_layer": 1.0,
    },
    "style_transfer": {
        "attn_qkv": 0.3,
        "attn_out": 0.3,
        "mlp": 0.2,
        "adaln": 1.0,
        "input_proj": 0.2,
        "llm_cond_proj": 1.0,
        "final_layer": 0.3,
    },
    "attn_only": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 0.0,
        "adaln": 0.0,
        "input_proj": 0.0,
        "llm_cond_proj": 0.0,
        "final_layer": 0.0,
    },
    "mlp_only": {
        "attn_qkv": 0.0,
        "attn_out": 0.0,
        "mlp": 1.0,
        "adaln": 0.0,
        "input_proj": 0.0,
        "llm_cond_proj": 0.0,
        "final_layer": 1.0,
    },
    "early_blocks": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 1.0,
        "adaln": 1.0,
        "input_proj": 1.0,
        "llm_cond_proj": 1.0,
        "final_layer": 0.0,
    },
    "late_blocks": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "mlp": 1.0,
        "adaln": 1.0,
        "input_proj": 0.0,
        "llm_cond_proj": 0.0,
        "final_layer": 1.0,
    },
    "custom": None,
}

_DEFAULT_BLOCK_VECTOR = ",".join(["1.0"] * NUM_IDEOGRAM4_BLOCKS)


def _parse_vector(text, expected_len):
    try:
        vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    except ValueError:
        vals = [1.0] * expected_len
    if len(vals) < expected_len:
        vals.extend([1.0] * (expected_len - len(vals)))
    return vals[:expected_len]


class Ideogram4LoraBlockWeight:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(IDEOGRAM4_BLOCK_PRESETS.keys()), {
                    "default": "all_enabled",
                }),
                "attn_qkv": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Attention QKV projection weight",
                }),
                "attn_out": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Attention output projection weight",
                }),
                "mlp": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "SwiGLU MLP (w1/w2/w3) weight",
                }),
                "adaln": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "AdaLN modulation weight (timestep conditioning)",
                }),
                "input_proj": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Input projection (latent→hidden) weight",
                }),
                "llm_cond_proj": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "LLM conditioning projection (text→hidden) weight",
                }),
                "final_layer": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Final output layer weight",
                }),
                "block_vector": ("STRING", {
                    "default": _DEFAULT_BLOCK_VECTOR,
                    "multiline": True,
                    "tooltip": "Per-block multiplier (34 values, comma-separated). Applied on top of layer type weights.",
                }),
            },
        }

    RETURN_TYPES = ("IDEOGRAM4_BLOCK_WEIGHTS",)
    RETURN_NAMES = ("block_weights",)
    FUNCTION = "configure"
    CATEGORY = "Smart LoRA"

    def configure(
        self, preset, attn_qkv, attn_out, mlp, adaln,
        input_proj, llm_cond_proj, final_layer, block_vector,
    ):
        if preset != "custom" and preset in IDEOGRAM4_BLOCK_PRESETS:
            layer_weights = IDEOGRAM4_BLOCK_PRESETS[preset].copy()
        else:
            layer_weights = {
                "attn_qkv": attn_qkv,
                "attn_out": attn_out,
                "mlp": mlp,
                "adaln": adaln,
                "input_proj": input_proj,
                "llm_cond_proj": llm_cond_proj,
                "final_layer": final_layer,
            }

        bw = _parse_vector(block_vector, NUM_IDEOGRAM4_BLOCKS)

        return ({
            "layer_weights": layer_weights,
            "block_weights": bw,
        },)
