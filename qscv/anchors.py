"""Anchor masks A_q from an open-vocabulary segmenter.

``GroundedSAM2``  : Grounding DINO (HF transformers) boxes -> SAM 2 box prompt. Default for real data.
``ToyAnchorSegmenter`` : colour + shape lookup for the synthetic smoke-test data.
"""
from __future__ import annotations

import re
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from .judge import COLORS


class GroundedSAM2:
    def __init__(self, dino_id: str = "IDEA-Research/grounding-dino-base", sam2_id: str = "facebook/sam2-hiera-large",
                 box_thr: float = 0.3, text_thr: float = 0.25, sam_predictor=None, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(dino_id)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(self.device).eval()
        if sam_predictor is None:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            sam_predictor = SAM2ImagePredictor.from_pretrained(sam2_id)
        self.sam = sam_predictor
        self.box_thr, self.text_thr = box_thr, text_thr

    def boxes(self, img: Image.Image, phrase: str):
        text = phrase.strip().lower().rstrip(".") + "."
        inp = self.proc(images=img, text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.det(**inp)
        try:
            res = self.proc.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=self.box_thr, text_threshold=self.text_thr,
                target_sizes=[img.size[::-1]])[0]
        except TypeError:  # transformers < 4.51 names it box_threshold
            res = self.proc.post_process_grounded_object_detection(
                out, inp.input_ids, box_threshold=self.box_thr, text_threshold=self.text_thr,
                target_sizes=[img.size[::-1]])[0]
        return res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()

    def __call__(self, img: Image.Image, phrases: List[str], exclude: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """One mask per anchor phrase (highest-scoring box). Empty mask if nothing is detected."""
        h, w = img.size[1], img.size[0]
        out = []
        self.sam.set_image(np.asarray(img.convert("RGB")))
        for p in phrases:
            bx, sc = self.boxes(img, p)
            if len(bx) == 0:
                out.append(np.zeros((h, w), bool)); continue
            b = bx[int(np.argmax(sc))]
            with self.torch.inference_mode():
                masks, scores, _ = self.sam.predict(box=b[None], multimask_output=False)
            out.append(masks[0].astype(bool))
        return out


SHAPES = ("circle", "square", "triangle")


class ToyAnchorSegmenter:
    """Finds the largest connected component of the named colour (shape word is checked by fill ratio)."""

    def __call__(self, img: Image.Image, phrases: List[str], exclude=None) -> List[np.ndarray]:
        a = np.asarray(img.convert("RGB")).astype(np.float32)
        out = []
        for p in phrases:
            words = re.findall(r"[a-z]+", p.lower())
            col = next((w for w in words if w in COLORS), None)
            shp = next((w for w in words if w in SHAPES), None)
            if col is None:
                out.append(np.zeros(a.shape[:2], bool)); continue
            hit = (np.linalg.norm(a - np.array(COLORS[col], np.float32), axis=-1) < 45).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(hit)
            best, best_area = None, 0
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                fill = area / max(1, w * h)
                s = "square" if fill > 0.9 else ("circle" if fill > 0.68 else "triangle")
                if shp and s != shp:
                    continue
                if area > best_area:
                    best, best_area = i, area
            out.append(lab == best if best is not None else np.zeros(a.shape[:2], bool))
        return out
