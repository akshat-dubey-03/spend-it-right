"""Optional language model, through any OpenAI-compatible chat endpoint.

Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL to switch it on. It is used only to
understand what the manager typed and to word an answer. It never supplies a
figure: budgets are read from the manager's own text, and a reworded answer is
thrown away if it contains a number that was not in the facts.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def available() -> bool:
    return all(os.getenv(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))


def chat(system: str, user: str, timeout: int = 20) -> str:
    body = json.dumps({
        "model": os.environ["LLM_MODEL"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
    }).encode()
    request = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_API_KEY"]})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def numbers_in(text: str) -> set:
    return {m.replace(",", "").rstrip(".") for m in NUMBER.findall(text)}


def reword(facts: str) -> str:
    """Friendlier wording of `facts`; falls back to `facts` on any doubt."""
    if not available():
        return facts
    try:
        text = chat("Rewrite this for a busy marketing manager in at most 4 short sentences. "
                    "Keep every number and creator ID exactly as written. Add no new facts.", facts).strip()
    except Exception:  # network, quota or format problem: the plain answer still works
        return facts
    return text if text and numbers_in(text) <= numbers_in(facts) else facts


# "approve" is deliberately missing: only the manager's own clear words approve a plan.
FOLLOW_UPS = ("why_not", "why", "exclude", "include", "budget", "safe", "reach", "balanced", "avoid")


def follow_up(text: str) -> str | None:
    """What a reply to the plan is asking for, when the word rules could not tell."""
    if not available():
        return None
    try:
        word = chat("A manager is replying to a creator spending plan. Reply with exactly one of: "
                    + ", ".join(FOLLOW_UPS) + ", none.", text).strip().strip(".\"'").lower()
    except Exception:
        return None
    return word if word in FOLLOW_UPS else None


def understand(text: str, categories: list) -> dict | None:
    """Ask the model which categories the campaign needs. No numbers are taken from it."""
    if not available():
        return None
    try:
        reply = chat(
            "You read a campaign goal. Reply with JSON only: "
            '{"categories": [...], "avoid": [...]}. Use only names from this list: ' + json.dumps(categories), text)
        data = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
        return {k: [c for c in data.get(k, []) if c in categories] for k in ("categories", "avoid")}
    except Exception:
        return None
