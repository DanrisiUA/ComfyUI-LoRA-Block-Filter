import os
import re
import logging

import comfy.utils
import folder_paths

logger = logging.getLogger("SmartLoRA.FluxFilter")

_FLUX_DOUBLE_RE = re.compile(
    r"double_blocks[_.](\d+)[_.](img_attn|img_mlp|txt_attn|txt_mlp)"
)
_FLUX_SINGLE_RE = re.compile(
    r"single_blocks[_.](\d+)[_.]linear"
)


def _load_lora_file(path):
    try:
        return comfy.utils.load_torch_file(path, safe_load=True)
    except (RuntimeError, Exception):
        pass
    from safetensors.torch import load_file
    return load_file(path, device="cpu")


def _get_key_weight(key, config):
    lw = config["layer_weights"]
    dbv = config["double_block_weights"]
    sbv = config["single_block_weights"]

    m = _FLUX_DOUBLE_RE.search(key)
    if m:
        idx = int(m.group(1))
        layer = m.group(2)
        bw = dbv[idx] if idx < len(dbv) else 1.0
        return round(bw * lw.get(layer, 1.0), 4)

    m = _FLUX_SINGLE_RE.search(key)
    if m:
        idx = int(m.group(1))
        bw = sbv[idx] if idx < len(sbv) else 1.0
        return round(bw * lw.get("single_linear", 1.0), 4)

    return 1.0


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


class FluxLoraFilter:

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
                "block_weights": ("FLUX_BLOCK_WEIGHTS",),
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

        groups = _group_by_weight(loaded, config)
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
            logger.error(f"FluxLoraFilter: {e}")
            return (model, clip, f"ERROR: {e}")
