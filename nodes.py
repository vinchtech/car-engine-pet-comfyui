from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFilter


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


def _item_color(item_id: str) -> Tuple[int, int, int]:
    digest = hashlib.sha1(item_id.encode("utf-8")).digest()
    # bright-ish deterministic color
    r = 64 + (digest[0] % 160)
    g = 64 + (digest[1] % 160)
    b = 64 + (digest[2] % 160)
    return int(r), int(g), int(b)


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

        for item in items:
            item_id = str(item.get("id") or item.get("name") or "item")
            x, y, w, h = _get_item_rect(item)
            if w <= 0 or h <= 0:
                continue
            r = _get_item_rotation_deg(item)
            pts = _rotated_rect_polygon_px(
                x=x,
                y=y,
                w=w,
                h=h,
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

        for item in items:
            cur = str(item.get("id") or item.get("name") or "")
            if not target or cur != target:
                continue
            x, y, w, h = _get_item_rect(item)
            if w <= 0 or h <= 0:
                continue
            r = _get_item_rotation_deg(item)
            pts = _rotated_rect_polygon_px(
                x=x,
                y=y,
                w=w,
                h=h,
                rotation_deg=r,
                canvas_w=cw,
                canvas_h=ch,
                out_w=int(width),
                out_h=int(height),
            )
            if not pts:
                continue

            mask_draw.polygon(pts, fill=255)
            matched += 1
            # Only the first match (ids are expected to be unique)
            break

        controls = _get_item_controls(item) if matched else {}
        feather_pct = _clamp(_get_control_number(controls, "feather", 0.0), 0.0, 100.0)
        strength_pct = _clamp(_get_control_number(controls, "strength", 100.0), 0.0, 100.0)

        if matched and feather_pct > 0.0:
            # Feather is specified as 0..100. Interpret as % of half the min item dimension.
            item_w_px = (w / cw) * float(width) if cw > 0 else 0.0
            item_h_px = (h / ch) * float(height) if ch > 0 else 0.0
            base = max(0.0, min(item_w_px, item_h_px) * 0.5)
            radius_px = _clamp((feather_pct / 100.0) * base, 0.0, 256.0)
            if radius_px >= 0.5:
                mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=radius_px))

        mask = (np.asarray(mask_img).astype(np.float32) / 255.0).clip(0.0, 1.0)
        if matched:
            mask = (mask * (strength_pct / 100.0)).clip(0.0, 1.0)

        debug = {
            "ok": True,
            "matched": matched,
            "strength": float(strength_pct / 100.0),
            "feather_pct": float(feather_pct),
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
            t = it.get("type")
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


NODE_CLASS_MAPPINGS = {
    "CarEnginePetPipeline": CarEnginePetPipeline,
    "CEPCanvasDecode": CEPCanvasDecode,
    "CEPRenderCanvas": CEPRenderCanvas,
    "CEPItemMask": CEPItemMask,
    "CEPPromptCompose": CEPPromptCompose,
    "CEPDebug": CEPDebug,
    "CEPItemPrompt": CEPItemPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CarEnginePetPipeline": "Car Engine Pet Pipeline (Draft)",
    "CEPCanvasDecode": "CEP: Canvas Decode (Stub)",
    "CEPRenderCanvas": "CEP: Render Canvas (Stub)",
    "CEPItemMask": "CEP: Item Mask (Stub)",
    "CEPPromptCompose": "CEP: Prompt Compose (Stub)",
    "CEPDebug": "CEP: Debug (Stub)",
    "CEPItemPrompt": "CEP: Item Prompt",
}
