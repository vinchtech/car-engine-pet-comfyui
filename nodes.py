from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFilter

# NOTE: deploy pipeline smoke-test (no functional changes).


def _safe_json_loads(text: str) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    raw = (text or "").strip()
    if not raw:
        return {}, warnings
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if parsed is None:
        return {}, warnings
    if not isinstance(parsed, dict):
        raise ValueError("Canvas JSON must decode to an object")
    return parsed, warnings


def _parse_hex_color(color: str, fallback: str) -> Tuple[int, int, int]:
    try:
        rgb = ImageColor.getrgb(color)
        if isinstance(rgb, tuple) and len(rgb) >= 3:
            return int(rgb[0]), int(rgb[1]), int(rgb[2])
    except Exception:
        pass
    rgb = ImageColor.getrgb(fallback)
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def _pil_to_image_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0  # HWC
    return torch.from_numpy(arr)[None, ...]  # 1,H,W,3


def _mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    # mask: HxW float32 0..1
    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
    mask = np.clip(mask, 0.0, 1.0)
    return torch.from_numpy(mask)[None, ...]  # 1,H,W


def _mask_batch_to_tensor(mask_batch: np.ndarray) -> torch.Tensor:
    # mask_batch: NxHxW float32 0..1
    if mask_batch.dtype != np.float32:
        mask_batch = mask_batch.astype(np.float32)
    mask_batch = np.clip(mask_batch, 0.0, 1.0)
    return torch.from_numpy(mask_batch)  # N,H,W


def _item_color(item_id: str) -> Tuple[int, int, int]:
    digest = hashlib.sha1(item_id.encode("utf-8")).digest()
    # bright-ish deterministic color
    r = 64 + (digest[0] % 160)
    g = 64 + (digest[1] % 160)
    b = 64 + (digest[2] % 160)
    return int(r), int(g), int(b)


def _truncate_str(s: Any, max_len: int) -> Any:
    if not isinstance(s, str):
        return s
    if len(s) <= max_len:
        return s
    return s[: max(0, max_len - 3)] + "..."


def _truncate_meta(value: Any, max_str_len: int, depth: int = 0) -> Any:
    # Keep node output reasonably small for auditing and UI display.
    if depth > 4:
        return "<max-depth>"
    if isinstance(value, str):
        return _truncate_str(value, max_str_len)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_truncate_meta(v, max_str_len, depth + 1) for v in value[:200]]
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in list(value.items())[:200]:
            out[str(k)] = _truncate_meta(v, max_str_len, depth + 1)
        return out
    return _truncate_str(str(value), max_str_len)


def _read_safetensors_header(path: str, max_header_bytes: int = 64 * 1024 * 1024) -> Dict[str, Any]:
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError("Invalid safetensors file (missing header length)")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len <= 0 or header_len > max_header_bytes:
            raise ValueError(f"Safetensors header length out of bounds: {header_len}")
        header_bytes = f.read(int(header_len))
        if len(header_bytes) != int(header_len):
            raise ValueError("Invalid safetensors file (truncated header)")
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid safetensors header JSON: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors header (expected object)")
        return header


def _safetensors_tensor_names(header: Dict[str, Any]) -> List[str]:
    return [k for k in header.keys() if isinstance(k, str) and k != "__metadata__"]


def _guess_sd_family(keys: List[str], meta: Dict[str, Any] | None) -> str:
    # Heuristics:
    # - SDXL checkpoints typically contain "conditioner.*" keys (dual CLIP / embeddings).
    # - SD1/2 checkpoints typically contain "cond_stage_model.*" keys.
    # - Some checkpoints have explicit metadata.
    if isinstance(meta, dict):
        v = meta.get("modelspec.architecture") or meta.get("modelspec.model_type") or meta.get("sd_version")
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if "sdxl" in s or "xl" in s:
                return "sdxl"
            if "sd1" in s or "sd2" in s:
                return "sd1/2"

    if any(k.startswith("conditioner.") for k in keys):
        return "sdxl"
    if any(k.startswith("cond_stage_model.") for k in keys):
        return "sd1/2"
    return "unknown"


def _probe_unet_in_channels(header: Dict[str, Any]) -> Tuple[str, int | None, List[int] | None]:
    candidates = [
        "model.diffusion_model.input_blocks.0.0.weight",
        "diffusion_model.input_blocks.0.0.weight",
        "unet.conv_in.weight",
    ]
    for key in candidates:
        spec = header.get(key)
        if isinstance(spec, dict):
            shape = spec.get("shape")
            if isinstance(shape, list) and len(shape) >= 2 and all(isinstance(x, int) for x in shape):
                return key, int(shape[1]), [int(x) for x in shape]
    # Fallback: try to find something that looks like conv_in.
    for key, spec in header.items():
        if not isinstance(key, str):
            continue
        if "conv_in.weight" not in key and "input_blocks.0.0.weight" not in key:
            continue
        if isinstance(spec, dict):
            shape = spec.get("shape")
            if isinstance(shape, list) and len(shape) >= 2 and all(isinstance(x, int) for x in shape):
                return key, int(shape[1]), [int(x) for x in shape]
    return "", None, None


def _match_filter(name: str, flt: str) -> bool:
    t = (flt or "").strip()
    if not t:
        return True
    # Allow regex syntax:
    # - /pattern/        (case-insensitive by default)
    # - /pattern/i       (explicit flag)
    if len(t) > 2 and t.startswith("/") and t.count("/") >= 2:
        last = t.rfind("/")
        if last > 0:
            pattern = t[1:last]
            flags = t[last + 1 :]
            re_flags = 0
            if "i" in flags:
                re_flags |= re.IGNORECASE
            else:
                # Maintain prior behavior: /re/ is case-insensitive by default.
                if flags == "":
                    re_flags |= re.IGNORECASE
            try:
                r = re.compile(pattern, re_flags)
                return bool(r.search(name))
            except Exception:
                return t.lower() in name.lower()
    return t.lower() in name.lower()


def _iter_items(canvas: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = canvas.get("items")
    if isinstance(items, list):
        return [x for x in items if isinstance(x, dict)]
    return []


def _get_canvas_size(canvas: Dict[str, Any]) -> Tuple[float, float]:
    c = canvas.get("canvas")
    if isinstance(c, dict):
        w = float(c.get("w") or c.get("width") or 0) if c.get("w") or c.get("width") else 0.0
        h = float(c.get("h") or c.get("height") or 0) if c.get("h") or c.get("height") else 0.0
        if w > 0 and h > 0:
            return w, h
    return 1.0, 1.0


def _get_item_rect(item: Dict[str, Any]) -> Tuple[float, float, float, float]:
    t = item.get("transform")
    if not isinstance(t, dict):
        return 0.0, 0.0, 0.0, 0.0
    x = float(t.get("x") or 0.0)
    y = float(t.get("y") or 0.0)
    w = float(t.get("w") or t.get("width") or 0.0)
    h = float(t.get("h") or t.get("height") or 0.0)
    return x, y, w, h


def _get_item_rotation_deg(item: Dict[str, Any]) -> float:
    t = item.get("transform")
    if isinstance(t, dict):
        r = t.get("rotation")
        if r is None:
            r = t.get("r")
        try:
            if r is not None:
                return float(r)
        except Exception:
            pass
    try:
        r2 = item.get("rotation")
        if r2 is not None:
            return float(r2)
    except Exception:
        pass
    return 0.0


def _get_item_z_index(item: Dict[str, Any]) -> float:
    t = item.get("transform")
    if isinstance(t, dict):
        z = t.get("zIndex")
        if z is None:
            z = t.get("z")
        try:
            if z is not None:
                return float(z)
        except Exception:
            pass
    try:
        z2 = item.get("zIndex")
        if z2 is not None:
            return float(z2)
    except Exception:
        pass
    return 0.0


def _get_item_controls(item: Dict[str, Any]) -> Dict[str, Any]:
    c = item.get("controls")
    if isinstance(c, dict):
        return c
    return {}


def _get_control_number(controls: Dict[str, Any], key: str, default: float) -> float:
    v = controls.get(key)
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _get_item_display(item: Dict[str, Any]) -> Dict[str, Any]:
    d = item.get("display")
    if isinstance(d, dict):
        return d
    return {}


def _get_item_source(item: Dict[str, Any]) -> Dict[str, Any]:
    s = item.get("source")
    if isinstance(s, dict):
        return s
    return {}


def _get_control_string(controls: Dict[str, Any], key: str, default: str) -> str:
    v = controls.get(key)
    if isinstance(v, str):
        return v
    return default


def _get_control_bool(controls: Dict[str, Any], key: str, default: bool) -> bool:
    v = controls.get(key)
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        if v == 1:
            return True
        if v == 0:
            return False
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "y", "on"):
            return True
        if s in ("0", "false", "no", "n", "off"):
            return False
    return bool(default)


def _normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    item_id = str(item.get("id") or item.get("name") or "item")
    item_type = item.get("type")
    item_type_str = item_type.strip() if isinstance(item_type, str) and item_type.strip() else ""

    x, y, w, h = _get_item_rect(item)
    rotation = _get_item_rotation_deg(item)
    z_index = _get_item_z_index(item)

    controls = _get_item_controls(item)
    prompt = _get_control_string(controls, "prompt", "").strip()
    negative_prompt = _get_control_string(
        controls,
        "negativePrompt",
        _get_control_string(controls, "negative_prompt", "").strip(),
    ).strip()
    strength = _clamp(_get_control_number(controls, "strength", 100.0), 0.0, 100.0)
    opacity = _clamp(_get_control_number(controls, "opacity", 100.0), 0.0, 100.0)
    feather = _clamp(_get_control_number(controls, "feather", 0.0), 0.0, 100.0)
    mask_grow = _clamp(
        _get_control_number(controls, "maskGrow", _get_control_number(controls, "grow", 0.0)),
        -100.0,
        100.0,
    )
    enabled = _get_control_bool(controls, "enabled", True)
    use_as_style = _get_control_bool(controls, "useAsStyle", True)

    display = _get_item_display(item)
    source = _get_item_source(item)

    return {
        "id": item_id,
        "type": item_type_str,
        "transform": {
            "x": float(x),
            "y": float(y),
            "w": float(w),
            "h": float(h),
            "rotation": float(rotation),
            "zIndex": float(z_index),
        },
        "controls": {
            "prompt": prompt,
            "negativePrompt": negative_prompt,
            "strength": float(strength),
            "opacity": float(opacity),
            "feather": float(feather),
            "maskGrow": float(mask_grow),
            "enabled": bool(enabled),
            "useAsStyle": bool(use_as_style),
        },
        "display": display,
        "source": source,
    }


def _rotated_rect_polygon_px(
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    rotation_deg: float,
    canvas_w: float,
    canvas_h: float,
    out_w: int,
    out_h: int,
) -> List[Tuple[float, float]]:
    # Canvas-space rect -> pixel polygon, rotated around rect center.
    if canvas_w <= 0 or canvas_h <= 0:
        return []
    sx = float(out_w) / float(canvas_w)
    sy = float(out_h) / float(canvas_h)

    cx = (x + (w / 2.0)) * sx
    cy = (y + (h / 2.0)) * sy
    hw = (w * sx) / 2.0
    hh = (h * sy) / 2.0

    theta = float(rotation_deg) * (np.pi / 180.0)
    c = float(np.cos(theta))
    s = float(np.sin(theta))

    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    pts: List[Tuple[float, float]] = []
    for dx, dy in corners:
        rx = (dx * c) - (dy * s)
        ry = (dx * s) + (dy * c)
        pts.append((cx + rx, cy + ry))
    return pts


class CarEnginePetPipeline:
    """
    Draft node placeholder.

    The goal is to consolidate complex "canvas -> controls -> chains" logic into
    code (not UI spaghetti) and expose a single stable node interface.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas_json": ("STRING", {"multiline": True, "default": "{}"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 50.0}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("debug_json",)
    FUNCTION = "run"
    CATEGORY = "car-engine-pet"

    def run(
        self,
        canvas_json: str,
        prompt: str,
        negative_prompt: str,
        seed: int,
        steps: int,
        cfg: float,
    ) -> Tuple[str]:
        try:
            canvas_payload = json.loads(canvas_json) if canvas_json else {}
        except Exception as exc:
            raise ValueError(f"Invalid canvas_json: {exc}") from exc

        if canvas_payload is not None and not isinstance(canvas_payload, dict):
            raise ValueError("canvas_json must decode to an object")

        debug: Dict[str, Any] = {
            "ok": True,
            "received": {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
            },
            "canvas_keys": sorted(canvas_payload.keys()),
        }

        return (json.dumps(debug, indent=2),)


class CEPInspectModels:
    """
    Inspect local ComfyUI model files and return safetensors header metadata + light heuristics.

    Notes:
    - "img2img support" is not a checkpoint feature; any diffusion checkpoint can be used for
      img2img by providing an init image/latent and setting denoise < 1.0.
    - We *can* infer whether a checkpoint looks like an inpaint model (e.g. UNet in_channels=9).
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model_type": ("STRING", {"default": "checkpoints"}),
                "filter": ("STRING", {"default": ""}),
                "limit": ("INT", {"default": 50, "min": 1, "max": 5000}),
                "include_paths": ("BOOLEAN", {"default": False}),
                "include_metadata": ("BOOLEAN", {"default": True}),
                "include_tensor_keys": ("BOOLEAN", {"default": False}),
                "max_metadata_str_len": ("INT", {"default": 2000, "min": 64, "max": 20000}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report_json", "report_txt")
    FUNCTION = "report"
    CATEGORY = "car-engine-pet"
    OUTPUT_NODE = True

    def report(
        self,
        model_type: str,
        filter: str,
        limit: int,
        include_paths: bool,
        include_metadata: bool,
        include_tensor_keys: bool,
        max_metadata_str_len: int,
    ) -> Tuple[str, str]:
        try:
            import folder_paths  # type: ignore
        except Exception as exc:
            raise RuntimeError(f"ComfyUI folder_paths not available: {exc}") from exc

        t0 = time.time()
        model_type = (model_type or "").strip() or "checkpoints"
        flt = (filter or "").strip()

        available_types = sorted(list(getattr(folder_paths, "folder_names_and_paths", {}).keys()))
        try:
            filenames = list(folder_paths.get_filename_list(model_type))
        except Exception:
            debug = {
                "ok": False,
                "error": f"Unknown model_type '{model_type}'",
                "available_types": available_types,
            }
            return (json.dumps(debug, indent=2), json.dumps(debug, indent=2))

        filenames = [fn for fn in filenames if isinstance(fn, str)]
        filenames.sort()
        matched = [fn for fn in filenames if _match_filter(fn, flt)]
        matched = matched[: max(1, int(limit))]

        models: List[Dict[str, Any]] = []
        for fn in matched:
            full = None
            try:
                full = folder_paths.get_full_path(model_type, fn)
            except Exception:
                full = None

            entry: Dict[str, Any] = {"name": fn, "type": model_type}

            if full and include_paths:
                entry["path"] = full

            if full and os.path.exists(full):
                try:
                    entry["size_bytes"] = int(os.path.getsize(full))
                except Exception:
                    pass

            ext = os.path.splitext(fn)[1].lower()
            entry["ext"] = ext

            if not full or not os.path.exists(full):
                entry["ok"] = False
                entry["error"] = "File not found on server"
                models.append(entry)
                continue

            if ext != ".safetensors":
                entry["ok"] = True
                entry["note"] = "Not a .safetensors file; header inspection skipped"
                models.append(entry)
                continue

            try:
                header = _read_safetensors_header(full)
                meta = header.get("__metadata__") if include_metadata else None
                meta = meta if isinstance(meta, dict) else None

                tensor_names = _safetensors_tensor_names(header)
                family = _guess_sd_family(tensor_names, meta)
                in_key, in_ch, in_shape = _probe_unet_in_channels(header)

                entry["ok"] = True
                entry["tensor_count"] = int(len(tensor_names))
                entry["analysis"] = {
                    "family_guess": family,
                    "unet_in_weight_key": in_key,
                    "unet_in_channels": in_ch,
                    "unet_in_shape": in_shape,
                    "is_inpaint_guess": bool(in_ch == 9),
                    "supports_txt2img": True,
                    "supports_img2img": True,
                    "supports_inpaint": bool(in_ch == 9),
                }

                if meta is not None:
                    entry["metadata"] = _truncate_meta(meta, int(max_metadata_str_len))

                if include_tensor_keys:
                    # Don't explode output: include first N and a count.
                    entry["tensor_keys"] = tensor_names[:200]
                    entry["tensor_keys_truncated"] = bool(len(tensor_names) > 200)
            except Exception as exc:
                entry["ok"] = False
                entry["error"] = str(exc)

            models.append(entry)

        t1 = time.time()

        report = {
            "ok": True,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_type": model_type,
            "filter": flt,
            "limit": int(limit),
            "available_types": available_types,
            "matched": len(models),
            "models": models,
            "timing_ms": int((t1 - t0) * 1000.0),
        }

        lines: List[str] = []
        lines.append(f"model_type: {model_type}")
        if flt:
            lines.append(f"filter: {flt}")
        lines.append(f"matched: {len(models)}")
        lines.append("")
        for m in models:
            name = str(m.get("name") or "")
            ok = bool(m.get("ok"))
            if not ok:
                lines.append(f"- {name}: ERROR ({m.get('error')})")
                continue

            size_b = m.get("size_bytes")
            size_mb = ""
            try:
                if isinstance(size_b, int) and size_b > 0:
                    size_mb = f"{(float(size_b) / (1024.0 * 1024.0)):.1f}MB"
            except Exception:
                size_mb = ""

            analysis = m.get("analysis") if isinstance(m.get("analysis"), dict) else {}
            fam = analysis.get("family_guess") or "unknown"
            in_ch = analysis.get("unet_in_channels")
            inpaint = analysis.get("is_inpaint_guess")
            lines.append(
                f"- {name}{(' (' + size_mb + ')') if size_mb else ''}: family={fam} in_channels={in_ch} inpaint={inpaint}"
            )

        report_json = json.dumps(report, indent=2)
        report_txt = "\n".join(lines) + "\n"

        # Output-node convention: return UI payload so results are visible in /history.
        return {
            "ui": {"report_json": [report_json], "report_txt": [report_txt]},
            "result": (report_json, report_txt),
        }


class CEPCanvasDecode:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas_json": ("STRING", {"multiline": True, "default": "{}"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("canvas", "warnings")
    FUNCTION = "decode"
    CATEGORY = "car-engine-pet"

    def decode(self, canvas_json: str) -> Tuple[str, str]:
        canvas, warnings = _safe_json_loads(canvas_json)

        # Minimal normalization: ensure keys exist if absent.
        if "items" not in canvas:
            canvas["items"] = []
        if "canvas" not in canvas:
            canvas["canvas"] = {"w": 1, "h": 1}

        return (json.dumps(canvas, indent=2, sort_keys=True), "\n".join(warnings))


class CEPRenderCanvas:
    """
    Low-resolution stub renderer.

    Renders item bounding boxes as colored rectangles onto an RGB image and
    returns an alpha-style union mask.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "width": ("INT", {"default": 256, "min": 32, "max": 2048}),
                "height": ("INT", {"default": 256, "min": 32, "max": 2048}),
                "background": ("STRING", {"default": "#202020"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "debug_json")
    FUNCTION = "render"
    CATEGORY = "car-engine-pet"

    def render(self, canvas: str, width: int, height: int, background: str) -> Tuple[torch.Tensor, torch.Tensor, str]:
        payload, warnings = _safe_json_loads(canvas)
        cw, ch = _get_canvas_size(payload)
        items = _iter_items(payload)

        bg = _parse_hex_color(background, "#202020")
        img = Image.new("RGB", (int(width), int(height)), bg)
        draw = ImageDraw.Draw(img)

        mask_img = Image.new("L", (int(width), int(height)), 0)
        mask_draw = ImageDraw.Draw(mask_img)

        for raw in items:
            norm = _normalize_item(raw)
            controls = norm.get("controls") if isinstance(norm.get("controls"), dict) else {}
            if not bool(controls.get("enabled", True)):
                continue

            item_id = str(norm.get("id") or "item")
            x, y, w, h = _get_item_rect(norm)
            if w <= 0 or h <= 0:
                continue

            grow_pct = _clamp(float(controls.get("maskGrow") or 0.0), -100.0, 100.0)
            grow_scale = max(0.01, 1.0 + (grow_pct / 100.0))
            w2 = w * grow_scale
            h2 = h * grow_scale
            x2 = x - ((w2 - w) / 2.0)
            y2 = y - ((h2 - h) / 2.0)

            r = _get_item_rotation_deg(norm)
            pts = _rotated_rect_polygon_px(
                x=x2,
                y=y2,
                w=w2,
                h=h2,
                rotation_deg=r,
                canvas_w=cw,
                canvas_h=ch,
                out_w=int(width),
                out_h=int(height),
            )
            if not pts:
                continue

            color = _item_color(item_id)
            draw.polygon(pts, outline=color)
            # Union mask (no feather here; this is just a visual helper)
            mask_draw.polygon(pts, fill=255)

        debug = {
            "ok": True,
            "canvas_size": {"w": cw, "h": ch},
            "items_seen": len(items),
            "warnings": warnings,
        }

        mask = (np.asarray(mask_img).astype(np.float32) / 255.0).clip(0.0, 1.0)
        return (_pil_to_image_tensor(img), _mask_to_tensor(mask), json.dumps(debug, indent=2))


class CEPItemMask:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "item_id": ("STRING", {"default": ""}),
                "width": ("INT", {"default": 256, "min": 32, "max": 2048}),
                "height": ("INT", {"default": 256, "min": 32, "max": 2048}),
            }
        }

    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("mask", "debug_json")
    FUNCTION = "mask"
    CATEGORY = "car-engine-pet"

    def mask(self, canvas: str, item_id: str, width: int, height: int) -> Tuple[torch.Tensor, str]:
        payload, warnings = _safe_json_loads(canvas)
        cw, ch = _get_canvas_size(payload)
        items = _iter_items(payload)
        target = (item_id or "").strip()

        mask_img = Image.new("L", (int(width), int(height)), 0)
        mask_draw = ImageDraw.Draw(mask_img)
        matched = 0
        disabled = False
        controls: Dict[str, Any] = {}
        matched_w = 0.0
        matched_h = 0.0
        mask_grow_pct = 0.0

        for raw in items:
            cur = str(raw.get("id") or raw.get("name") or "")
            if not target or cur != target:
                continue
            norm = _normalize_item(raw)
            controls = norm.get("controls") if isinstance(norm.get("controls"), dict) else {}
            if not bool(controls.get("enabled", True)):
                disabled = True
                controls = {}
                break

            x, y, w, h = _get_item_rect(norm)
            if w <= 0 or h <= 0:
                continue
            mask_grow_pct = _clamp(float(controls.get("maskGrow") or 0.0), -100.0, 100.0)
            grow_scale = max(0.01, 1.0 + (mask_grow_pct / 100.0))
            w2 = w * grow_scale
            h2 = h * grow_scale
            x2 = x - ((w2 - w) / 2.0)
            y2 = y - ((h2 - h) / 2.0)

            r = _get_item_rotation_deg(norm)
            pts = _rotated_rect_polygon_px(
                x=x2,
                y=y2,
                w=w2,
                h=h2,
                rotation_deg=r,
                canvas_w=cw,
                canvas_h=ch,
                out_w=int(width),
                out_h=int(height),
            )
            if not pts:
                continue

            mask_draw.polygon(pts, fill=255)
            matched = 1
            matched_w = w2
            matched_h = h2
            # Only the first match (ids are expected to be unique)
            break

        feather_pct = _clamp(_get_control_number(controls, "feather", 0.0), 0.0, 100.0)
        strength_pct = _clamp(_get_control_number(controls, "strength", 100.0), 0.0, 100.0)
        opacity_pct = _clamp(_get_control_number(controls, "opacity", 100.0), 0.0, 100.0)

        if matched and feather_pct > 0.0:
            # Feather is specified as 0..100. Interpret as % of half the min item dimension.
            item_w_px = (matched_w / cw) * float(width) if cw > 0 else 0.0
            item_h_px = (matched_h / ch) * float(height) if ch > 0 else 0.0
            base = max(0.0, min(item_w_px, item_h_px) * 0.5)
            radius_px = _clamp((feather_pct / 100.0) * base, 0.0, 256.0)
            if radius_px >= 0.5:
                mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=radius_px))

        mask = (np.asarray(mask_img).astype(np.float32) / 255.0).clip(0.0, 1.0)
        if matched:
            weight = float(strength_pct / 100.0) * float(opacity_pct / 100.0)
            mask = (mask * weight).clip(0.0, 1.0)

        debug = {
            "ok": True,
            "matched": matched,
            "disabled": disabled,
            "strength": float(strength_pct / 100.0),
            "opacity": float(opacity_pct / 100.0),
            "feather_pct": float(feather_pct),
            "maskGrowPct": float(mask_grow_pct),
            "warnings": warnings,
        }
        return (_mask_to_tensor(mask), json.dumps(debug, indent=2))


class CEPPromptCompose:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "base_prompt": ("STRING", {"multiline": True, "default": ""}),
                "slider": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0}),
                "include_items_summary": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("positive_text", "negative_text", "debug_json")
    FUNCTION = "compose"
    CATEGORY = "car-engine-pet"

    def compose(self, canvas: str, base_prompt: str, slider: float, include_items_summary: bool) -> Tuple[str, str, str]:
        payload, warnings = _safe_json_loads(canvas)
        items = _iter_items(payload)

        types: List[str] = []
        for it in items:
            norm = _normalize_item(it)
            controls = norm.get("controls") if isinstance(norm.get("controls"), dict) else {}
            if not bool(controls.get("enabled", True)):
                continue

            t = norm.get("type")
            if isinstance(t, str) and t.strip():
                types.append(t.strip())

        summary = ""
        if include_items_summary and types:
            uniq = ", ".join(sorted(set(types)))
            summary = f"\n\nCanvas items: {uniq}."

        positive = (base_prompt or "").strip()
        if positive:
            positive = f"{positive}{summary}\n\nslider={float(slider):.3f}"
        else:
            positive = f"slider={float(slider):.3f}{summary}"

        negative = ""

        debug = {
            "ok": True,
            "items_count": len(items),
            "types": sorted(set(types)),
            "warnings": warnings,
        }
        return (positive, negative, json.dumps(debug, indent=2))


class CEPDebug:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "extra": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "debug"
    CATEGORY = "car-engine-pet"

    def debug(self, canvas: str, extra: str) -> Tuple[str]:
        payload, warnings = _safe_json_loads(canvas)
        out = {
            "ok": True,
            "warnings": warnings,
            "canvas": payload,
            "extra": extra or "",
        }
        return (json.dumps(out, indent=2),)


class CEPItemPrompt:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "item_id": ("STRING", {"default": ""}),
                "fallback_to_type": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("prompt", "strength", "debug_json")
    FUNCTION = "prompt"
    CATEGORY = "car-engine-pet"

    def prompt(self, canvas: str, item_id: str, fallback_to_type: bool) -> Tuple[str, float, str]:
        payload, warnings = _safe_json_loads(canvas)
        items = _iter_items(payload)
        target = (item_id or "").strip()

        for item in items:
            cur = str(item.get("id") or item.get("name") or "")
            if target and cur != target:
                continue

            controls = _get_item_controls(item)
            if not _get_control_bool(controls, "enabled", True):
                debug = {
                    "ok": True,
                    "found": True,
                    "disabled": True,
                    "item_id": cur,
                    "warnings": warnings,
                }
                return ("", 0.0, json.dumps(debug, indent=2))

            prompt = controls.get("prompt")
            prompt_text = prompt.strip() if isinstance(prompt, str) else ""

            if not prompt_text and fallback_to_type:
                t = item.get("type")
                if isinstance(t, str) and t.strip():
                    prompt_text = t.strip()

            strength_pct = _clamp(_get_control_number(controls, "strength", 100.0), 0.0, 100.0)

            debug = {
                "ok": True,
                "found": True,
                "item_id": cur,
                "strength": float(strength_pct / 100.0),
                "warnings": warnings,
            }
            return (prompt_text, float(strength_pct / 100.0), json.dumps(debug, indent=2))

        debug = {
            "ok": True,
            "found": False,
            "item_id": target,
            "warnings": warnings,
        }
        return ("", 0.0, json.dumps(debug, indent=2))


class CEPCanvasExtractBatch:
    """
    Extract a batch of item masks and metadata from the rich canvas JSON.

    Outputs are designed for:
    - regional prompting workflows (masks + per-item prompt/weights)
    - debug/dev artifacts (preview image + JSON dumps)
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "width": ("INT", {"default": 512, "min": 32, "max": 4096}),
                "height": ("INT", {"default": 512, "min": 32, "max": 4096}),
                "max_items": ("INT", {"default": 8, "min": 1, "max": 128}),
                "sort_by_zindex": ("BOOLEAN", {"default": True}),
                "apply_strength": ("BOOLEAN", {"default": True}),
                "apply_opacity": ("BOOLEAN", {"default": True}),
                "apply_feather": ("BOOLEAN", {"default": True}),
                "include_union_mask": ("BOOLEAN", {"default": True}),
                "include_debug_image": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MASK", "MASK", "STRING", "STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = (
        "masks",
        "union_mask",
        "item_ids_json",
        "items_json",
        "prompts_json",
        "debug_image",
        "debug_json",
    )
    FUNCTION = "extract"
    CATEGORY = "car-engine-pet"

    def extract(
        self,
        canvas: str,
        width: int,
        height: int,
        max_items: int,
        sort_by_zindex: bool,
        apply_strength: bool,
        apply_opacity: bool,
        apply_feather: bool,
        include_union_mask: bool,
        include_debug_image: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, str, str, str, torch.Tensor, str]:
        payload, warnings = _safe_json_loads(canvas)

        schema = payload.get("schema")
        if schema and isinstance(schema, str) and schema != "car-engine-pet/canvas@1":
            warnings.append(f"Unexpected schema: {schema}")
        if not schema:
            # Allow legacy payloads, but surface a hint for debugging.
            warnings.append("Missing schema (expected car-engine-pet/canvas@1)")

        cw, ch = _get_canvas_size(payload)
        raw_items = _iter_items(payload)

        items = raw_items[:]
        if sort_by_zindex:
            items.sort(key=lambda it: _get_item_z_index(it))

        selected: List[Dict[str, Any]] = []
        for it in items:
            norm = _normalize_item(it)
            c = norm.get("controls") if isinstance(norm.get("controls"), dict) else {}
            if not bool(c.get("enabled", True)):
                continue
            t = norm.get("transform") or {}
            if float(t.get("w") or 0.0) <= 0.0 or float(t.get("h") or 0.0) <= 0.0:
                continue
            selected.append(norm)
            if len(selected) >= int(max_items):
                break

        n = len(selected)
        masks_np = np.zeros((max(1, n), int(height), int(width)), dtype=np.float32)
        item_ids: List[str] = []
        prompts: List[Dict[str, Any]] = []

        debug_rgba = Image.new("RGBA", (int(width), int(height)), (0, 0, 0, 0))
        debug_draw = ImageDraw.Draw(debug_rgba)

        for idx, it in enumerate(selected):
            item_id = str(it.get("id") or f"item_{idx}")
            item_ids.append(item_id)

            t = it.get("transform") or {}
            x = float(t.get("x") or 0.0)
            y = float(t.get("y") or 0.0)
            w = float(t.get("w") or 0.0)
            h = float(t.get("h") or 0.0)
            r = float(t.get("rotation") or 0.0)
            z = float(t.get("zIndex") or 0.0)

            c = it.get("controls") or {}
            prompt_text = str(c.get("prompt") or "")
            negative_prompt_text = str(c.get("negativePrompt") or c.get("negative_prompt") or "")
            strength_pct = _clamp(float(c.get("strength") or 100.0), 0.0, 100.0)
            opacity_pct = _clamp(float(c.get("opacity") or 100.0), 0.0, 100.0)
            feather_pct = _clamp(float(c.get("feather") or 0.0), 0.0, 100.0)
            mask_grow_pct = _clamp(float(c.get("maskGrow") or c.get("grow") or 0.0), -100.0, 100.0)
            enabled = bool(c.get("enabled", True))
            use_as_style = bool(c.get("useAsStyle", True))

            strength01 = strength_pct / 100.0
            opacity01 = opacity_pct / 100.0
            weight = 1.0
            if apply_strength:
                weight *= strength01
            if apply_opacity:
                weight *= opacity01

            prompts.append(
                {
                    "id": item_id,
                    "prompt": prompt_text,
                    "negativePrompt": negative_prompt_text,
                    "strength01": float(strength01),
                    "opacity01": float(opacity01),
                    "featherPct": float(feather_pct),
                    "maskGrowPct": float(mask_grow_pct),
                    "enabled": bool(enabled),
                    "useAsStyle": bool(use_as_style),
                    "zIndex": float(z),
                }
            )

            grow_scale = max(0.01, 1.0 + (mask_grow_pct / 100.0))
            w2 = w * grow_scale
            h2 = h * grow_scale
            x2 = x - ((w2 - w) / 2.0)
            y2 = y - ((h2 - h) / 2.0)

            pts = _rotated_rect_polygon_px(
                x=x2,
                y=y2,
                w=w2,
                h=h2,
                rotation_deg=r,
                canvas_w=cw,
                canvas_h=ch,
                out_w=int(width),
                out_h=int(height),
            )
            if not pts:
                continue

            mask_img = Image.new("L", (int(width), int(height)), 0)
            mask_draw = ImageDraw.Draw(mask_img)
            mask_draw.polygon(pts, fill=255)

            if apply_feather and feather_pct > 0.0:
                item_w_px = (w2 / cw) * float(width) if cw > 0 else 0.0
                item_h_px = (h2 / ch) * float(height) if ch > 0 else 0.0
                base = max(0.0, min(item_w_px, item_h_px) * 0.5)
                radius_px = _clamp((feather_pct / 100.0) * base, 0.0, 256.0)
                if radius_px >= 0.5:
                    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=radius_px))

            mask = (np.asarray(mask_img).astype(np.float32) / 255.0).clip(0.0, 1.0)
            mask = (mask * float(weight)).clip(0.0, 1.0)
            masks_np[idx, :, :] = mask

            if include_debug_image:
                color = _item_color(item_id)
                fill = (color[0], color[1], color[2], 40)
                outline = (color[0], color[1], color[2], 220)
                debug_draw.polygon(pts, fill=fill, outline=outline)

        if include_union_mask and n > 0:
            union = np.max(masks_np[:n, :, :], axis=0)
        else:
            union = np.zeros((int(height), int(width)), dtype=np.float32)

        if include_debug_image:
            bg = Image.new("RGB", (int(width), int(height)), (27, 31, 42))
            bg.paste(debug_rgba, mask=debug_rgba.split()[-1])
            debug_image_tensor = _pil_to_image_tensor(bg)
        else:
            debug_image_tensor = _pil_to_image_tensor(
                Image.new("RGB", (int(width), int(height)), (0, 0, 0))
            )

        debug = {
            "ok": True,
            "schema": schema or "",
            "canvas_size": {"w": float(cw), "h": float(ch)},
            "items_seen": len(raw_items),
            "items_emitted": n,
            "width": int(width),
            "height": int(height),
            "warnings": warnings,
        }

        masks_tensor = _mask_batch_to_tensor(
            masks_np[:n, :, :] if n > 0 else masks_np[:1, :, :]
        )
        union_tensor = _mask_to_tensor(union)

        return (
            masks_tensor,
            union_tensor,
            json.dumps(item_ids),
            json.dumps(selected),
            json.dumps(prompts),
            debug_image_tensor,
            json.dumps(debug, indent=2),
        )


class CEPBatchMaskToImage:
    """
    Convert a MASK batch (BxHxW) into an IMAGE batch (BxHxWx3).
    Useful for saving per-layer masks as dev artifacts via SaveImage.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "masks": ("MASK",),
                "invert": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "debug_json")
    FUNCTION = "to_image"
    CATEGORY = "car-engine-pet"

    def to_image(self, masks: torch.Tensor, invert: bool) -> Tuple[torch.Tensor, str]:
        if not isinstance(masks, torch.Tensor):
            raise ValueError("masks must be a torch.Tensor")

        m = masks.float()
        if m.dim() == 2:
            m = m[None, ...]
        if m.dim() != 3:
            raise ValueError(f"masks must have shape [B,H,W] (got {tuple(m.shape)})")

        m = torch.clamp(m, 0.0, 1.0)
        if invert:
            m = 1.0 - m

        images = m.unsqueeze(-1).repeat(1, 1, 1, 3)
        debug = {
            "ok": True,
            "batch": int(images.shape[0]),
            "height": int(images.shape[1]),
            "width": int(images.shape[2]),
        }
        return (images, json.dumps(debug, indent=2))


class CEPItemMeta:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "canvas": ("STRING", {"multiline": True, "default": "{}"}),
                "item_id": ("STRING", {"default": ""}),
                "fallback_to_type": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = (
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "STRING",
    )
    RETURN_NAMES = (
        "meta_json",
        "display_gallery_id",
        "source_gallery_id",
        "trigger_words_json",
        "prompt",
        "strength",
        "opacity",
        "feather_pct",
        "debug_json",
    )
    FUNCTION = "meta"
    CATEGORY = "car-engine-pet"

    def meta(
        self, canvas: str, item_id: str, fallback_to_type: bool
    ) -> Tuple[str, str, str, str, str, float, float, float, str]:
        payload, warnings = _safe_json_loads(canvas)
        items = _iter_items(payload)
        target = (item_id or "").strip()

        for item in items:
            cur = str(item.get("id") or item.get("name") or "")
            if target and cur != target:
                continue

            norm = _normalize_item(item)
            controls = norm.get("controls") or {}

            prompt_text = str(controls.get("prompt") or "").strip()
            if not prompt_text and fallback_to_type:
                t = str(norm.get("type") or "").strip()
                if t:
                    prompt_text = t

            strength01 = float(
                _clamp(float(controls.get("strength") or 100.0), 0.0, 100.0) / 100.0, 0.0, 1.0
            )
            opacity01 = float(
                _clamp(float(controls.get("opacity") or 100.0), 0.0, 100.0) / 100.0, 0.0, 1.0
            )
            feather_pct = float(_clamp(float(controls.get("feather") or 0.0), 0.0, 100.0))

            display = norm.get("display") if isinstance(norm.get("display"), dict) else {}
            source = norm.get("source") if isinstance(norm.get("source"), dict) else {}

            display_id = str(display.get("galleryItemId") or "")
            source_id = str(source.get("galleryItemId") or "")
            trigger_words = source.get("triggerWords")
            if not isinstance(trigger_words, list):
                trigger_words = []

            debug = {"ok": True, "found": True, "item_id": cur, "warnings": warnings}

            return (
                json.dumps(norm, indent=2),
                display_id,
                source_id,
                json.dumps(trigger_words),
                prompt_text,
                strength01,
                opacity01,
                feather_pct,
                json.dumps(debug, indent=2),
            )

        debug = {"ok": True, "found": False, "item_id": target, "warnings": warnings}
        return ("{}", "", "", "[]", "", 0.0, 0.0, 0.0, json.dumps(debug, indent=2))


NODE_CLASS_MAPPINGS = {
    "CarEnginePetPipeline": CarEnginePetPipeline,
    "CEPInspectModels": CEPInspectModels,
    "CEPCanvasDecode": CEPCanvasDecode,
    "CEPRenderCanvas": CEPRenderCanvas,
    "CEPItemMask": CEPItemMask,
    "CEPPromptCompose": CEPPromptCompose,
    "CEPDebug": CEPDebug,
    "CEPItemPrompt": CEPItemPrompt,
    "CEPCanvasExtractBatch": CEPCanvasExtractBatch,
    "CEPBatchMaskToImage": CEPBatchMaskToImage,
    "CEPItemMeta": CEPItemMeta,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CarEnginePetPipeline": "Car Engine Pet Pipeline (Draft)",
    "CEPInspectModels": "CEP: Inspect Models",
    "CEPCanvasDecode": "CEP: Canvas Decode (Stub)",
    "CEPRenderCanvas": "CEP: Render Canvas (Stub)",
    "CEPItemMask": "CEP: Item Mask (Stub)",
    "CEPPromptCompose": "CEP: Prompt Compose (Stub)",
    "CEPDebug": "CEP: Debug (Stub)",
    "CEPItemPrompt": "CEP: Item Prompt",
    "CEPCanvasExtractBatch": "CEP: Canvas Extract (Batch)",
    "CEPBatchMaskToImage": "CEP: Batch Mask To Image",
    "CEPItemMeta": "CEP: Item Meta",
}
