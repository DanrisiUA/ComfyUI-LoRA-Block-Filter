import os
import re
import logging

import comfy.utils
import folder_paths

logger = logging.getLogger("SmartLoRA.Ideogram4Filter")

# Ideogram 4 LoRA key patterns (ai-toolkit format: diffusion_model.*)
# Transformer has 34 layers with: attention (qkv, norm_q, norm_k, o), feed_forward (w1, w2, w3),
# attention_norm1/2, ffn_norm1/2, adaln_modulation
# Plus global: input_proj, llm_cond_proj, llm_cond_norm, t_embedding, adaln_proj, final_layer

_IDEOGRAM4_BLOCK_RE = re.compile(
    r"layers[_.](\d+)[_.]"
    r"(attention\.qkv|attention\.o|attention\.norm_q|attention\.norm_k"
    r"|feed_forward\.w1|feed_forward\.w2|feed_forward\.w3"
    r"|attention_norm1|attention_norm2|ffn_norm1|ffn_norm2"
    r"|adaln_modulation)"
)

_IDEOGRAM4_GLOBAL_RE = re.compile(
    r"(input_proj|llm_cond_proj|llm_cond_norm|t_embedding|adaln_proj"
    r"|final_layer|embed_image_indicator)"
)

_LAYER_TYPE_MAP = {
    "attention.qkv": "attn_qkv",
    "attention.o": "attn_out",
    "attention.norm_q": "attn_qkv",
    "attention.norm_k": "attn_qkv",
    "feed_forward.w1": "mlp",
    "feed_forward.w2": "mlp",
    "feed_forward.w3": "mlp",
    "attention_norm1": "attn_qkv",
    "attention_norm2": "attn_qkv",
    "ffn_norm1": "mlp",
    "ffn_norm2": "mlp",
    "adaln_modulation": "adaln",
}

_GLOBAL_TYPE_MAP = {
    "input_proj": "input_proj",
    "llm_cond_proj": "llm_cond_proj",
    "llm_cond_norm": "llm_cond_proj",
    "t_embedding": "adaln",
    "adaln_proj": "adaln",
    "final_layer": "final_layer",
    "embed_image_indicator": "input_proj",
}


def _load_lora_file(path):
    try:
        return comfy.utils.load_torch_file(path, safe_load=True)
    except (RuntimeError, Exception):
        pass
    from safetensors.torch import load_file
    return load_file(path, device="cpu")


def _get_key_weight(key, config):
    lw = config["layer_weights"]
    bw = config["block_weights"]

    m = _IDEOGRAM4_BLOCK_RE.search(key)
    if m:
        idx = int(m.group(1))
        raw_type = m.group(2)
        norm_type = _LAYER_TYPE_MAP.get(raw_type, "mlp")
        block_mult = bw[idx] if idx < len(bw) else 1.0
        layer_mult = lw.get(norm_type, 1.0)
        return round(block_mult * layer_mult, 4)

    m = _GLOBAL_TYPE_MAP_match(key)
    if m:
        layer_mult = lw.get(m, 1.0)
        return round(layer_mult, 4)

    return 1.0


def _GLOBAL_TYPE_MAP_match(key):
    m = _IDEOGRAM4_GLOBAL_RE.search(key)
    if m:
        return _GLOBAL_TYPE_MAP.get(m.group(1), None)
    return None


def _group_by_weight(loaded, config):
    groups = {}
    for key, patches in loaded.items():
        mult = _get_key_weight(key, config)
        if mult == 0.0:
            continue
        groups.setdefault(mult, {})[key] = patches
    return groups


def _clean_path(p):
    if not p:
        return p
    return p.strip().strip('"').strip("'")


class Ideogram4LoraFilter:

    def __init__(self):
        self.loaded_lora = None
        self.loaded_lora_path = None

    @classmethod
    def INPUT_TYPES(cls):
        lora_list = sorted(folder_paths.get_filename_list("loras"))
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (lora_list,),
                "strength_model": ("FLOAT", {
                    "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                }),
                "block_weights": ("IDEOGRAM4_BLOCK_WEIGHTS",),
                "enabled": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "folder_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "forceInput": True,
                }),
                "lora_name_override": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "info")
    FUNCTION = "process"
    CATEGORY = "Smart LoRA"

    @staticmethod
    def _resolve_path(lora_name, folder_path):
        if folder_path:
            candidate = os.path.join(folder_path, lora_name)
            if os.path.isfile(candidate):
                return candidate
        try:
            p = folder_paths.get_full_path("loras", lora_name)
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass
        if os.path.isabs(lora_name) and os.path.isfile(lora_name):
            return lora_name
        return None

    def _apply(self, model, lora_path, sm, config):
        import comfy.lora
        import comfy.lora_convert

        if lora_path == self.loaded_lora_path and self.loaded_lora is not None:
            lora_data = self.loaded_lora
        else:
            lora_data = _load_lora_file(lora_path)
            self.loaded_lora = lora_data
            self.loaded_lora_path = lora_path

        key_map = {}
        if model is not None:
            key_map = comfy.lora.model_lora_keys_unet(model.model, key_map)

        try:
            converted = comfy.lora_convert.convert_lora(lora_data)
        except Exception:
            converted = lora_data

        try:
            loaded = comfy.lora.load_lora(converted, key_map, log_missing=True)
        except Exception:
            loaded = {}
            for key in key_map:
                try:
                    partial = comfy.lora.load_lora(
                        converted, {key: key_map[key]}, log_missing=False,
                    )
                    loaded.update(partial)
                except Exception:
                    pass

        groups = _group_by_weight(loaded, config)
        total = sum(len(g) for g in groups.values())
        dropped = len(loaded) - total

        new_model = model.clone()

        for mult, patches in groups.items():
            new_model.add_patches(patches, sm * mult)

        return new_model, total, dropped

    def process(
        self, model, lora_name, strength_model,
        block_weights, enabled=True, folder_path="", lora_name_override="",
    ):
        if not enabled:
            return (model, "Disabled")

        filename = lora_name
        if lora_name_override and lora_name_override.strip():
            filename = lora_name_override.strip()

        folder_path = _clean_path(folder_path) or ""
        lora_path = self._resolve_path(filename, folder_path)

        if lora_path is None:
            return (model, f"LoRA not found: {filename}")

        try:
            result_model, kept, dropped = self._apply(
                model, lora_path, strength_model, block_weights,
            )
            info = (
                f"{filename} "
                f"(str:{strength_model:.2f}) "
                f"{kept} keys, {dropped} filtered"
            )
            return (result_model, info)
        except Exception as e:
            logger.error(f"Ideogram4LoraFilter: {e}")
            return (model, f"ERROR: {e}")
