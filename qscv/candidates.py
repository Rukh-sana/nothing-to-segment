"""Candidate masks from a reasoning segmenter.

``SegZeroCandidates`` follows the official Seg-Zero inference script (github.com/dvlab-research/Seg-Zero,
inference_scripts/infer.py): the reasoning model sees an 840x840 image, answers with
<answer>{"bbox": [...], "points_1": [...], "points_2": [...]}</answer>, and SAM 2 turns box + 2 points into a mask.
Candidate 0 is the greedy (top-1) answer; candidates 1..N-1 are temperature samples.

Candidates are cached per query as ``<cand_dir>/<id>.npz`` with
    masks  : (N, H, W) bool (bit-packed on disk)
    sam    : (N,) SAM 2 predicted IoU
    greedy : index of the greedy candidate (always 0)
"""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

SEGZERO_TEMPLATE = (
    "Please find '{Question}' with bbox and points."
    "Compare the difference between objects and find the most closely matched one."
    "Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
    "Output the one bbox and points of two largest inscribed circles inside the interested object in JSON format."
    "i.e., <think> thinking process here </think>"
    "<answer>{Answer}</answer>"
)
SEGZERO_EXAMPLE = "{'bbox': [10,100,200,210], 'points_1': [30,110], 'points_2': [35,180]}"


def save_candidates(path: str, masks: np.ndarray, sam: np.ndarray, extra: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    masks = masks.astype(bool)
    np.savez_compressed(path, packed=np.packbits(masks, axis=-1), shape=np.array(masks.shape),
                        sam=np.asarray(sam, np.float32), greedy=np.array(0),
                        extra=np.array(json.dumps(extra or {})))


def load_candidates(path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    z = np.load(path, allow_pickle=False)
    shp = tuple(z["shape"])
    masks = np.unpackbits(z["packed"], axis=-1, count=shp[-1]).astype(bool).reshape(shp)
    return masks, z["sam"], json.loads(str(z["extra"]))


def parse_segzero(text: str, xf: float, yf: float):
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if not m:
        return None
    raw = m.group(1).replace("'", '"')
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", raw)]
        if len(nums) < 4:
            return None
        d = {"bbox": nums[:4]}
        if len(nums) >= 8:
            d["points_1"], d["points_2"] = nums[4:6], nums[6:8]
    if isinstance(d, list):
        d = d[0] if d else {}
    bk = next((k for k in d if "bbox" in k.lower()), None)
    if bk is None or len(d[bk]) != 4:
        return None
    b = d[bk]
    box = [b[0] * xf, b[1] * yf, b[2] * xf, b[3] * yf]
    pks = [k for k in d if "point" in k.lower()][:2]
    pts = [[d[k][0] * xf, d[k][1] * yf] for k in pks if len(d[k]) == 2]
    return box, pts


class SegZeroCandidates:
    def __init__(self, model_id: str = "Ricky06662/Seg-Zero-7B", sam2_id: str = "facebook/sam2-hiera-large",
                 load_4bit: bool = True, temperature: float = 1.0, top_p: float = 0.95, resize: int = 840):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_quant_type="nf4")
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, padding_side="left")
        self.sam = SAM2ImagePredictor.from_pretrained(sam2_id)
        self.temperature, self.top_p, self.resize = temperature, top_p, resize

    def _generate(self, img: Image.Image, query: str, n: int, sample: bool) -> List[str]:
        from qwen_vl_utils import process_vision_info
        msg = [{"role": "user", "content": [
            {"type": "image", "image": img.resize((self.resize, self.resize), Image.BILINEAR)},
            {"type": "text", "text": SEGZERO_TEMPLATE.format(Question=query.lower().strip("."), Answer=SEGZERO_EXAMPLE)}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        ims, vids = process_vision_info(msg)
        inp = self.proc(text=[text], images=ims, videos=vids, padding=True, return_tensors="pt").to(self.model.device)
        gk = dict(max_new_tokens=1024, use_cache=True, num_return_sequences=n)
        gk.update(dict(do_sample=True, temperature=self.temperature, top_p=self.top_p) if sample else dict(do_sample=False))
        with self.torch.inference_mode():
            ids = self.model.generate(**inp, **gk)
        return self.proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    def __call__(self, img: Image.Image, query: str, n: int = 8):
        img = img.convert("RGB")
        W, H = img.size
        xf, yf = W / self.resize, H / self.resize
        texts = self._generate(img, query, 1, False) + (self._generate(img, query, n - 1, True) if n > 1 else [])
        masks, scores, outs = [], [], []
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            self.sam.set_image(np.asarray(img))
            for t in texts:
                parsed = parse_segzero(t, xf, yf)
                if parsed is None:
                    masks.append(np.zeros((H, W), bool)); scores.append(0.0); outs.append(t); continue
                box, pts = parsed
                kw = dict(box=np.array(box, np.float32), multimask_output=True)
                if pts:
                    kw.update(point_coords=np.array(pts, np.float32), point_labels=np.ones(len(pts), np.int32))
                m, s, _ = self.sam.predict(**kw)
                j = int(np.argmax(s))
                masks.append(m[j].astype(bool)); scores.append(float(s[j])); outs.append(t)
        return np.stack(masks), np.array(scores, np.float32), {"texts": outs}
