import os
import re
import logging

import comfy.utils
import folder_paths

logger = logging.getLogger("SmartLoRA.AnimaFilter")

_ANIMA_BLOCK_RE = re.compile(
    r"blocks[_.](\d+)[_.]"
    r"(adaln_modulation_self_attn|adaln_modulation_cross_attn|adaln_modulation_mlp"
    r"|self_attn|cross_attn|mlp)"
)

_LAYER_TYPE_MAP = {
    "self_attn": "self_attn",
    "cross_attn": "cross_attn",
    "mlp": "mlp",
    "adaln_modulation_self_attn": "adaln_self_attn",
    "adaln_modulation_cross_attn": "adaln_cross_attn",
    "adaln_modulation_mlp": "adaln_mlp",
}


def _load_lora_file(path):
    try:
        return comfy.utils.load_torch_file(path, safe_load=True)
    except (RuntimeError, Exception):
        pass
    from safetensors.torch import load_file
    return load_file(path, device="cpu")


def _group_by_block_weights(loaded, config):
    layer_w = config["layer_weights"]
    block_v = config["block_weights"]
    groups = {}
    for key, patches in loaded.items():
        m = _ANIMA_BLOCK_RE.search(key)
        if m:
            idx = int(m.group(1))
            raw_type = m.group(2)
            norm_type = _LAYER_TYPE_MAP.get(raw_type, raw_type)
            bw = block_v[idx] if idx < len(block_v) else 1.0
            lw = layer_w.get(norm_type, 1.0)
            mult = round(bw * lw, 4)
        else:
            mult = 1.0
        if mult == 0.0:
            continue
        groups.setdefault(mult, {})[key] = patches
    return groups


def _clean_path(p):
    if not p:
        return p
    return p.strip().strip('"').strip("'")


class AnimaLoraFilter:

    def __init__(self):
        self.loaded_lora = None
        self.loaded_lora_path = None

    @classmethod
    def INPUT_TYPES(cls):
        lora_list = sorted(folder_paths.get_filename_list("loras"))
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_name": (lora_list,),
                "strength_model": ("FLOAT", {
                    "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                }),
                "strength_clip": ("FLOAT", {
                    "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                }),
                "block_weights": ("ANIMA_BLOCK_WEIGHTS",),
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

    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("model", "clip", "info")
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

    def _apply(self, model, clip, lora_path, sm, sc, config):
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
        if clip is not None:
            key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)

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

        groups = _group_by_block_weights(loaded, config)
        total = sum(len(g) for g in groups.values())
        dropped = len(loaded) - total

        new_model = model.clone() if model is not None else None
        new_clip = clip.clone() if clip is not None else None

        for mult, patches in groups.items():
            if new_model is not None:
                new_model.add_patches(patches, sm * mult)
            if new_clip is not None:
                new_clip.add_patches(patches, sc * mult)

        return new_model, new_clip, total, dropped

    def process(
        self, model, clip, lora_name, strength_model, strength_clip,
        block_weights, enabled=True, folder_path="", lora_name_override="",
    ):
        if not enabled:
            return (model, clip, "Disabled")

        filename = lora_name
        if lora_name_override and lora_name_override.strip():
            filename = lora_name_override.strip()

        folder_path = _clean_path(folder_path) or ""
        lora_path = self._resolve_path(filename, folder_path)

        if lora_path is None:
            return (model, clip, f"LoRA not found: {filename}")

        try:
            result_model, result_clip, kept, dropped = self._apply(
                model, clip, lora_path,
                strength_model, strength_clip, block_weights,
            )
            info = (
                f"{filename} "
                f"(m:{strength_model:.2f} c:{strength_clip:.2f}) "
                f"{kept} keys, {dropped} filtered"
            )
            return (result_model, result_clip, info)
        except Exception as e:
            logger.error(f"AnimaLoraFilter: {e}")
            return (model, clip, f"ERROR: {e}")
