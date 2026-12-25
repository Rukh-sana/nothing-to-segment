"""Query structuring: split a referring / reasoning query into a target phrase, anchor objects and a relation.

Two parsers with the same output:
  * ``LLMQueryParser``  – asks a (text-only) LLM for JSON; this is what the paper uses.
  * ``RuleQueryParser`` – deterministic regex fallback (no model, used offline and in tests).

Output dict:
    {"target": "cup", "anchors": ["laptop"], "relation": "left_of", "type": "relational"}
``type`` is "relational" when the query localises the target through another object, else "other".
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

# canonical relation -> surface patterns (longest first matters, handled by sorting below)
RELATION_PATTERNS: Dict[str, List[str]] = {
    "left_of": ["to the left of", "on the left of", "on the left side of", "left of", "at the left of"],
    "right_of": ["to the right of", "on the right of", "on the right side of", "right of", "at the right of"],
    "above": ["above", "over", "on top of", "on", "sitting on", "standing on", "lying on", "resting on", "atop"],
    "below": ["below", "under", "underneath", "beneath"],
    "near": ["next to", "beside", "near", "by", "close to", "adjacent to", "nearest to", "closest to", "against"],
    "between": ["between"],
    "inside": ["inside", "in", "within", "inside of"],
    "holding": ["holding", "carrying", "with", "wearing", "riding", "held by"],
    "behind": ["behind", "in back of"],
    "front_of": ["in front of", "before"],
}
_SURFACE = sorted([(p, r) for r, ps in RELATION_PATTERNS.items() for p in ps], key=lambda x: -len(x[0]))
_STOP_TAIL = re.compile(r"\b(and|that|which|who|where|while|because|so|to|,|\.|;)\b.*$")
_ARTICLES = re.compile(r"^(the|a|an|this|that|these|those|some|its|his|her|their)\s+")

LLM_PROMPT = (
    "Split the image request into the object to segment (target) and any other objects it is located by "
    "(anchors). Return JSON only with keys target (string), anchors (list of short noun phrases), relation "
    "(one of: left_of, right_of, above, below, near, between, inside, holding, behind, front_of, none). "
    "If the target is not located relative to another object, anchors is [] and relation is none.\n"
    "Request: \"{q}\"\nJSON:"
)


def _clean_np(s: str) -> str:
    s = s.strip().lower()
    s = _STOP_TAIL.sub("", s).strip()
    s = _ARTICLES.sub("", s).strip()
    return s.strip(" ,.?!")


class RuleQueryParser:
    """Regex parser. Conservative: only short anchor phrases count, so reasoning sentences mostly map to 'other'."""

    def __call__(self, query: str) -> dict:
        q = " " + query.lower().strip().rstrip("?.!") + " "
        for surface, rel in _SURFACE:
            m = re.search(r"\s" + re.escape(surface) + r"\s", q)
            if not m:
                continue
            head, tail = q[:m.start()].strip(), q[m.end():].strip()
            if rel == "between":
                parts = re.split(r"\s+and\s+", tail, maxsplit=1)
                anchors = [_clean_np(p) for p in parts if _clean_np(p)]
            else:
                anchors = [_clean_np(tail)] if _clean_np(tail) else []
            anchors = [a for a in anchors if 0 < len(a.split()) <= 4]
            target = _clean_np(head) or head
            if anchors and target:
                return {"target": target, "anchors": anchors, "relation": rel, "type": "relational"}
        return {"target": _clean_np(query) or query, "anchors": [], "relation": "none", "type": "other"}


class LLMQueryParser:
    """Uses any ``generate_text(prompt) -> str`` callable (e.g. the judge MLLM in text-only mode)."""

    def __init__(self, generate_text, fallback: Optional[RuleQueryParser] = None):
        self.generate_text = generate_text
        self.fallback = fallback or RuleQueryParser()

    def __call__(self, query: str) -> dict:
        try:
            raw = self.generate_text(LLM_PROMPT.format(q=query))
            js = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0))
            anchors = [a.strip().lower() for a in js.get("anchors", []) if isinstance(a, str) and a.strip()]
            rel = js.get("relation", "none") or "none"
            if rel not in RELATION_PATTERNS:
                rel = "none"
            out = {"target": str(js.get("target", query)).strip().lower(), "anchors": anchors[:3],
                   "relation": rel if anchors else "none"}
            out["type"] = "relational" if anchors else "other"
            return out
        except Exception:
            return self.fallback(query)
