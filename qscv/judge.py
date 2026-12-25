"""Frozen judge MLLM returning p_J(yes).

``HFJudge``    : any HF chat MLLM; default Qwen2.5-VL-7B-Instruct, 4-bit (the paper's judge).
``ToyJudge``   : a colour-counting stand-in for the synthetic smoke test. It is deliberately *blind to relations*,
                 which mimics the failure mode QSCV is designed around, and needs no GPU.

Both expose:
    p_yes(image, query)              -> "does this image contain what the request asks for?"
    p_yes_overlay(image, mask, query)-> "is the highlighted region what the request asks for?"
    generate_text(prompt)            -> free text (used by the LLM query parser)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from .views import overlay_view

CONTAINS_PROMPT = ("Request: \"{q}\"\nDoes this image contain what the request asks for? "
                   "Answer with a single word, Yes or No.")
OVERLAY_PROMPT = ("Request: \"{q}\"\nThe region highlighted in red is a candidate answer. Is the highlighted region "
                  "exactly what the request asks for? Answer with a single word, Yes or No.")


class JudgeCache:
    """Disk cache {key: p_yes}. Keys hash the view image, so identical views across candidates are judged once."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.d: Dict[str, float] = {}
        if path and os.path.exists(path):
            with open(path) as f:
                for line in f:
                    k, v = line.rstrip("\n").split("\t")
                    self.d[k] = float(v)
        self._fh = open(path, "a") if path else None

    @staticmethod
    def key(kind: str, query: str, img: Image.Image) -> str:
        h = hashlib.sha1()
        h.update(kind.encode()); h.update(query.encode()); h.update(img.tobytes()); h.update(str(img.size).encode())
        return h.hexdigest()

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v
        if self._fh:
            self._fh.write(f"{k}\t{v:.6f}\n"); self._fh.flush()


class BaseJudge:
    def __init__(self, cache: Optional[JudgeCache] = None):
        self.cache = cache or JudgeCache(None)
        self.calls = 0

    def _p(self, img: Image.Image, prompt: str) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def p_yes(self, img: Image.Image, query: str) -> float:
        k = JudgeCache.key("contains", query, img)
        v = self.cache.get(k)
        if v is None:
            v = self._p(img, CONTAINS_PROMPT.format(q=query)); self.calls += 1
            self.cache.put(k, v)
        return v

    def p_yes_overlay(self, img: Image.Image, mask: np.ndarray, query: str) -> float:
        ov = overlay_view(img, mask)
        k = JudgeCache.key("overlay", query, ov)
        v = self.cache.get(k)
        if v is None:
            v = self._p_overlay(img, mask, ov, OVERLAY_PROMPT.format(q=query), query); self.calls += 1
            self.cache.put(k, v)
        return v

    def _p_overlay(self, img, mask, ov, prompt, query) -> float:
        return self._p(ov, prompt)

    def generate_text(self, prompt: str) -> str:
        raise NotImplementedError


class HFJudge(BaseJudge):
    """Any Hugging Face image-text-to-text chat model. Defaults to Qwen2.5-VL-7B-Instruct (the paper's judge);
    a second judge family for the robustness study is e.g. OpenGVLab/InternVL3-8B-hf or
    llava-hf/llava-onevision-qwen2-7b-ov-hf."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", load_4bit: bool = True,
                 max_pixels: int = 768 * 28 * 28, cache: Optional[JudgeCache] = None, device_map: str = "auto"):
        super().__init__(cache)
        import torch
        from transformers import AutoProcessor
        kw = dict(torch_dtype=torch.bfloat16, device_map=device_map)
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_quant_type="nf4")
        self.torch = torch
        if "qwen2.5-vl" in model_id.lower():
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
            self.proc = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)
        else:
            from transformers import AutoModelForImageTextToText as Model
            self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = Model.from_pretrained(model_id, **kw).eval()
        tok = self.proc.tokenizer
        # every single-token spelling of yes / no; probabilities are summed over spellings
        self.yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ["Yes", "yes", " Yes", " yes", "YES"]})
        self.no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ["No", "no", " No", " no", "NO"]})

    def _inputs(self, img: Optional[Image.Image], prompt: str):
        content = ([{"type": "image"}] if img is not None else []) + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if img is None:
            return self.proc(text=[text], return_tensors="pt").to(self.model.device)
        return self.proc(text=[text], images=[img], return_tensors="pt").to(self.model.device)

    def _p(self, img: Image.Image, prompt: str) -> float:
        with self.torch.inference_mode():
            out = self.model(**self._inputs(img, prompt))
            logp = self.torch.log_softmax(out.logits[0, -1].float(), -1)
            ly = self.torch.logsumexp(logp[self.yes_ids], 0)
            ln = self.torch.logsumexp(logp[self.no_ids], 0)
            return float(self.torch.sigmoid(ly - ln))  # p(yes | yes or no)

    def generate_text(self, prompt: str, max_new_tokens: int = 128) -> str:
        with self.torch.inference_mode():
            inp = self._inputs(None, prompt)
            ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
            return self.proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


QwenJudge = HFJudge  # backwards-compatible name


# --------------------------------------------------------------------------------------------- toy judge
COLORS = {"red": (220, 40, 40), "green": (40, 180, 60), "blue": (40, 80, 220), "yellow": (235, 210, 40),
          "purple": (150, 60, 190), "orange": (245, 140, 30), "cyan": (40, 200, 210)}


def color_fraction(img: Image.Image, color: str, tol: float = 45.0, region: Optional[np.ndarray] = None) -> float:
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    hit = np.linalg.norm(a - np.array(COLORS[color], np.float32), axis=-1) < tol
    if region is not None:
        return float(hit[region].mean()) if region.any() else 0.0
    return float(hit.mean())


def target_color(query: str) -> Optional[str]:
    """Colour of the *target* phrase: the first colour word in the query."""
    for w in re.findall(r"[a-z]+", query.lower()):
        if w in COLORS:
            return w
    return None


class ToyJudge(BaseJudge):
    """Says 'yes' when enough clean pixels of the target colour are visible. Ignores shape and relations."""

    def __init__(self, scale: float = 0.004, cache: Optional[JudgeCache] = None):
        super().__init__(cache)
        self.scale = scale

    def _p(self, img: Image.Image, prompt: str) -> float:
        q = re.search(r'"(.*)"', prompt).group(1)
        c = target_color(q)
        if c is None:
            return 0.5
        f = color_fraction(img, c)
        return float(0.02 + 0.96 * (1 - np.exp(-f / self.scale)))

    def _p_overlay(self, img, mask, ov, prompt, query) -> float:
        c = target_color(query)
        if c is None or not mask.any():
            return 0.05
        purity = color_fraction(img, c, region=mask)            # how much of the mask is target-coloured
        return float(0.02 + 0.96 * purity ** 2)

    def generate_text(self, prompt: str) -> str:
        return "{}"
