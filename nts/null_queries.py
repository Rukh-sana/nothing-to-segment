"""Build "impossible" (no-target) questions from ReasonSeg: the ReasonSeg-Null test set.

For each ReasonSeg image we keep one real question and make edited versions that fit NOTHING in the image.
Four kinds:

  borrowed  : a question taken from a different image (automatic, no model)
  missing   : asks about a kind of object that is not in the image          (written by an MLLM that sees the image)
  property  : changes a property (colour, material, state, ...) so nothing fits   (MLLM)
  relation  : changes a position word so the relation no longer holds          (MLLM; only for questions with one)

Every edited question must then be checked by a person (review.html / review.csv) because the MLLM can be wrong.
Only rows marked keep=yes go into the final manifest.
"""
from __future__ import annotations

import csv
import html
import json
import os
import random
import re
from typing import Callable, Dict, Iterable, List, Optional

KINDS = ("borrowed", "missing", "property", "relation")

_EDIT_HEAD = (
    "Look at the image. This request refers to one object in it:\n"
    "\"{q}\"\n"
    "Rewrite the request so that NO object in this image fits it, by {how}. "
    "Keep the same style, tone and length as the original, and keep it natural. "
    "Do not mention that the object is missing.\n"
    "Reply with JSON only: {{\"edited\": \"...\", \"reason\": \"why nothing in the image fits\"}}"
)
EDIT_HOW = {
    "missing": "asking about a different kind of object that would be plausible in a similar scene "
               "but is clearly not in this image",
    "property": "changing one property of the target (colour, material, size, state, pattern or count) "
                "to a value that no object in this image has",
    "relation": "changing only the position or relation words (left/right, above/below, in front/behind, "
                "inside/outside, near/far, holding) so that the description no longer holds for any object",
}

# words that suggest the question locates the target by position or by another object
_REL_WORDS = re.compile(
    r"\b(left|right|above|below|under|underneath|beneath|behind|in front of|next to|beside|near|between|"
    r"on top of|inside|outside|holding|carrying|closest|nearest|farthest|top|bottom|middle|center|centre)\b",
    re.I)


def has_relation_words(q: str) -> bool:
    return bool(_REL_WORDS.search(q))


def edit_prompt(query: str, kind: str) -> str:
    return _EDIT_HEAD.format(q=query.strip(), how=EDIT_HOW[kind])


def parse_edit(text: str) -> Optional[str]:
    """Pull the edited question out of the MLLM reply; tolerant of code fences and single quotes."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        raw = m.group(0)
        for cand in (raw, raw.replace("'", '"')):
            try:
                d = json.loads(cand)
                e = str(d.get("edited", "")).strip()
                if e:
                    return e
            except Exception:
                pass
    m = re.search(r'"edited"\s*:\s*"([^"]+)"', text)
    return m.group(1).strip() if m else None


def one_per_image(rows: List[dict], seed: int = 0) -> List[dict]:
    """ReasonSeg has several questions per image; keep one (chosen at random, fixed seed) per image."""
    rng = random.Random(seed)
    by_img: Dict[str, List[dict]] = {}
    for r in rows:
        by_img.setdefault(r["image"], []).append(r)
    return [rng.choice(v) for _, v in sorted(by_img.items())]


def borrowed(rows: List[dict], seed: int = 0) -> List[dict]:
    """Give each image the question of another image (a derangement, so never its own)."""
    rng = random.Random(seed + 1)
    idx = list(range(len(rows)))
    if len(idx) < 2:
        return []
    while True:
        perm = idx[:]
        rng.shuffle(perm)
        if all(i != j for i, j in zip(idx, perm)):
            break
    return [dict(kind="borrowed", edited=rows[j]["query"], source_id=rows[j]["id"]) for j in perm]


def make_candidates(rows: List[dict], edit_fn: Optional[Callable[[str, str], str]],
                    kinds: Iterable[str] = KINDS, seed: int = 0) -> List[dict]:
    """rows: one real ReasonSeg row per image. edit_fn(image_path, prompt) -> MLLM text (None = borrowed only).
    Returns review rows (not yet checked by a person)."""
    out = []
    kinds = list(kinds)
    bor = borrowed(rows, seed) if "borrowed" in kinds else [None] * len(rows)
    for r, b in zip(rows, bor):
        base = dict(pair_id=r["id"], image=r["image"], mask=r.get("mask"), original=r["query"])
        if b is not None:
            out.append(dict(base, id=f"{r['id']}__null_borrowed", kind="borrowed", edited=b["edited"], keep=""))
        if edit_fn is None:
            continue
        for k in ("missing", "property", "relation"):
            if k not in kinds or (k == "relation" and not has_relation_words(r["query"])):
                continue
            e = parse_edit(edit_fn(r["image"], edit_prompt(r["query"], k)))
            if not e or e.strip().lower() == r["query"].strip().lower():
                continue
            out.append(dict(base, id=f"{r['id']}__null_{k}", kind=k, edited=e, keep=""))
    return out


# ------------------------------------------------------------------------------------------ review files
REVIEW_FIELDS = ["id", "kind", "keep", "original", "edited", "image", "mask", "pair_id"]


def write_review_csv(rows: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_review_csv(path: str) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _thumb_b64(image_path: str, mask_path: Optional[str], side: int = 360) -> str:
    """Small JPEG of the image with the ORIGINAL target outlined in green (so the reviewer sees what was meant)."""
    import base64
    import io

    import cv2
    import numpy as np
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    a = np.asarray(img).copy()
    if mask_path and os.path.exists(mask_path):
        m = (np.asarray(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(a, cs, -1, (0, 200, 0), max(2, int(max(a.shape[:2]) / 200)))
    im = Image.fromarray(a)
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def write_review_html(rows: List[dict], path: str) -> None:
    """One self-contained page: picture + original + edited question + Keep / Drop buttons.
    The 'Download decisions' button saves review_decisions.csv (id,keep) in the browser."""
    cards = []
    thumbs: Dict[str, str] = {}
    for r in rows:
        if r["image"] not in thumbs:
            thumbs[r["image"]] = _thumb_b64(r["image"], r.get("mask"))
        rid = html.escape(r["id"])
        cards.append(
            f"<div class='card'><img src='data:image/jpeg;base64,{thumbs[r['image']]}'>"
            f"<div class='txt'><div class='kind'>{html.escape(r['kind'])}</div>"
            f"<div><b>Original</b> (green outline): {html.escape(r['original'])}</div>"
            f"<div><b>Impossible version</b>: {html.escape(r['edited'])}</div>"
            f"<div class='q'>Does <i>nothing</i> in the picture fit the impossible version, and does it read naturally?</div>"
            f"<label><input type='radio' name='{rid}' value='yes'> Keep</label> "
            f"<label><input type='radio' name='{rid}' value='no'> Drop</label></div></div>")
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>ReasonSeg-Null review</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 12px}}
.card{{display:flex;gap:16px;border:1px solid #ccc;border-radius:8px;padding:12px;margin:12px 0}}
.card img{{width:360px;height:auto;border-radius:4px}}.txt div{{margin:6px 0}}
.kind{{font-weight:600;text-transform:uppercase;font-size:12px;color:#555}}.q{{color:#555;font-size:14px}}
button{{position:sticky;top:8px;padding:10px 16px;font-size:16px}}</style></head><body>
<h2>ReasonSeg-Null: check {len(rows)} impossible questions</h2>
<p>For each card, click <b>Keep</b> if no object in the picture fits the impossible version and it reads naturally.
Otherwise click <b>Drop</b>. When done, click the button and save the file next to review.csv.</p>
<button onclick="dl()">Download decisions</button>
{''.join(cards)}
<script>
function dl(){{const ids=[...new Set([...document.querySelectorAll('input[type=radio]')].map(e=>e.name))];
let s='id,keep\\n';let n=0;for(const id of ids){{const c=document.querySelector('input[name="'+CSS.escape(id)+'"]:checked');
if(c){{n++;}}s+='"'+id.replace(/"/g,'""')+'",'+(c?c.value:'')+'\\n';}}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{{type:'text/csv'}}));
a.download='review_decisions.csv';a.click();alert(n+' of '+ids.length+' decided');}}
</script></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(page)


def apply_decisions(review: List[dict], decisions_csv: Optional[str]) -> List[dict]:
    """Copy keep values from review_decisions.csv (from the HTML page) into the review rows."""
    if not decisions_csv:
        return review
    with open(decisions_csv, newline="") as f:
        dec = {r["id"]: r.get("keep", "") for r in csv.DictReader(f)}
    return [dict(r, keep=dec.get(r["id"], r.get("keep", ""))) for r in review]


def _yes(v: str) -> bool:
    return str(v).strip().lower() in ("yes", "y", "1", "true", "keep", "x")


def build_manifest(real_rows: List[dict], review: List[dict], split: str,
                   require_review: bool = True) -> List[dict]:
    """Final manifest = the real question of every image that has at least one kept null + the kept nulls.
    Real rows get kind="real"; nulls get has_target=False and mask=None."""
    kept = [r for r in review if _yes(r.get("keep", "")) or (not require_review and r.get("keep", "") == "")]
    pairs = {r["pair_id"] for r in kept}
    out = []
    for r in real_rows:
        if r["id"] in pairs:
            out.append(dict(r, kind="real", pair_id=r["id"], split=split))
    for r in kept:
        out.append(dict(id=r["id"], image=r["image"], query=r["edited"], mask=None, has_target=False,
                        dataset="reasonseg_null", split=split, kind=r["kind"], pair_id=r["pair_id"],
                        original=r["original"]))
    return out
