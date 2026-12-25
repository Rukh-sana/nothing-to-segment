"""Counterfactual views: keep (blur outside), erase (inpaint inside) and the matched shifted control R_i."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB")).copy()


def keep_view(img: Image.Image, mask: np.ndarray, blur_frac: float = 0.06, dim: float = 0.0) -> Image.Image:
    """Keep pixels inside ``mask``; replace the rest with a heavy Gaussian blur (CMF keep view).

    ``blur_frac`` sets the kernel as a fraction of the long image side, so the effect is resolution independent.
    ``dim`` optionally darkens the blurred context (0 = no dimming).
    """
    a = _to_np(img)
    k = int(max(a.shape[:2]) * blur_frac) | 1
    blurred = cv2.GaussianBlur(a, (k, k), 0)
    if dim > 0:
        blurred = (blurred * (1 - dim)).astype(np.uint8)
    m = mask.astype(bool)[..., None]
    return Image.fromarray(np.where(m, a, blurred))


class Inpainter:
    """LaMa when available (``simple-lama-inpainting``), else OpenCV Telea. Masks are dilated slightly first."""

    def __init__(self, backend: str = "auto", dilate_px: int = 7):
        self.dilate_px = dilate_px
        self.lama = None
        if backend in ("auto", "lama"):
            try:
                from simple_lama_inpainting import SimpleLama  # type: ignore
                self.lama = SimpleLama()
            except Exception:
                if backend == "lama":
                    raise
        self.backend = "lama" if self.lama is not None else "telea"

    def __call__(self, img: Image.Image, mask: np.ndarray) -> Image.Image:
        m = mask.astype(np.uint8)
        if self.dilate_px > 0:
            k = np.ones((self.dilate_px, self.dilate_px), np.uint8)
            m = cv2.dilate(m, k)
        if m.sum() == 0:
            return img.convert("RGB")
        if self.lama is not None:
            out = self.lama(img.convert("RGB"), Image.fromarray(m * 255))
            return out.resize(img.size) if out.size != img.size else out
        a = _to_np(img)
        r = int(max(3, min(15, np.sqrt(m.sum()) / 10)))
        return Image.fromarray(cv2.inpaint(a, m * 255, r, cv2.INPAINT_TELEA))


def erase_view(img: Image.Image, mask: np.ndarray, inpainter: Inpainter) -> Image.Image:
    return inpainter(img, mask)


def shifted_control(mask: np.ndarray, avoid: Optional[np.ndarray] = None, n_grid: int = 9,
                    min_inside: float = 0.9, seed: int = 0) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Area- and shape-matched control region R: a translated copy of ``mask``.

    Picks the translation (on an n_grid x n_grid grid) that keeps >= ``min_inside`` of the mask in frame and
    minimises overlap with ``mask`` and ``avoid`` (e.g. anchor masks). Ties are broken toward the smallest shift,
    so R stays in a similar image context. Returns (R, (dy, dx)).
    """
    h, w = mask.shape
    m = mask.astype(bool)
    area = m.sum()
    if area == 0:
        return m.copy(), (0, 0)
    ys, xs = np.nonzero(m)
    block = m | (avoid.astype(bool) if avoid is not None else False)
    best, best_key = None, None
    rng = np.random.default_rng(seed)
    dys = np.linspace(-ys.max(), h - 1 - ys.min(), n_grid).astype(int)
    dxs = np.linspace(-xs.max(), w - 1 - xs.min(), n_grid).astype(int)
    for dy in dys:
        for dx in dxs:
            if dy == 0 and dx == 0:
                continue
            ny, nx = ys + dy, xs + dx
            ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            if ok.mean() < min_inside:
                continue
            overlap = block[ny[ok], nx[ok]].mean()
            key = (round(float(overlap), 2), abs(dy) + abs(dx), rng.random())
            if best_key is None or key < best_key:
                best_key, best = key, (dy, dx)
    if best is None:  # mask too large to move: mirror it horizontally as a fallback control
        return m[:, ::-1].copy(), (0, 0)
    dy, dx = best
    r = np.zeros_like(m)
    ny, nx = ys + dy, xs + dx
    ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    r[ny[ok], nx[ok]] = True
    return r, (int(dy), int(dx))


def overlay_view(img: Image.Image, mask: np.ndarray, color=(255, 0, 0), alpha: float = 0.45,
                 contour: bool = True) -> Image.Image:
    """Image with the mask drawn as a translucent overlay + contour (input of the MLLM overlay judge)."""
    a = _to_np(img).astype(np.float32)
    m = mask.astype(bool)
    c = np.array(color, np.float32)
    a[m] = a[m] * (1 - alpha) + c * alpha
    a = a.astype(np.uint8)
    if contour and m.any():
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(a, cs, -1, tuple(int(x) for x in color), max(2, int(max(a.shape[:2]) / 300)))
    return Image.fromarray(a)
