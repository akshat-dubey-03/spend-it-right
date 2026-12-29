"""Understand what the manager typed and answer with one plan."""
from __future__ import annotations

import re

from . import llm
from .planner import compare, count, make_plan, rupees, why_not

CREATOR = re.compile(r"\bc\d{3,}\b", re.I)
MONEY = re.compile(r"(₹|\brs\.?|\binr)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|l|thousand|k)?(?![a-z0-9])", re.I)
UNITS = {"cr": 1e7, "crore": 1e7, "lakh": 1e5, "lac": 1e5, "l": 1e5, "thousand": 1e3, "k": 1e3}

# words in a goal -> categories that usually carry that kind of content
LEXICON = [
    (r"sunscreen|skin|beauty|make-?up|cosmetic|fashion|cloth|apparel", ["Howto & Style", "People & Blogs"]),
    (r"college|student|youth|gen ?z", ["Comedy", "Entertainment", "People & Blogs"]),
    (r"phone|laptop|gadget|\bapps?\b|software|tech|earbud|headphone", ["Science & Technology"]),
    (r"food|snack|drink|beverage|recipe|kitchen", ["Howto & Style", "People & Blogs"]),
    (r"\bgam(e|es|ing)\b", ["Gaming", "Comedy"]),
    (r"fitness|sport|cricket|shoe|protein|gym", ["Sports", "Howto & Style"]),
    (r"travel|hotel|trip|tourism", ["Travel & Events", "People & Blogs"]),
    (r"course|exam|learn|edtech|education|coaching", ["Education", "Science & Technology"]),
    (r"\bcars?\b|bike|scooter|vehicle", ["Autos & Vehicles"]),
    (r"movie|film|series|\bott\b", ["Entertainment", "Film & Animation"]),
]


def parse_money(text: str) -> int | None:
    text = CREATOR.sub(" ", text)
    found = []
    for match in MONEY.finditer(text):
        sign, number, unit = match.groups()
        value = float(number.replace(",", ""))
        unit = (unit or "").lower()
        unit = unit[:-1] if unit.endswith("s") else unit
        value *= UNITS.get(unit, 1)
        if sign or unit or value >= 10_000:  # "2 posts" or "Gen Z 18" is not a budget
            found.append(int(round(value)))
    return found[-1] if found else None


def goal_categories(text: str) -> list:
    out = []
    for pattern, categories in LEXICON:
        if re.search(pattern, text, re.I):
            out += [c for c in categories if c not in out]
    return out


def intent(text: str, has_plan: bool) -> str:
    low = text.lower().strip()
    ids = CREATOR.findall(low)
    if re.search(r"\b(approve|looks good|go ahead|lock it)\b", low):
        return "approve"
    if ids and re.search(r"why not|why isn'?t|what about|why didn'?t", low):
        return "why_not"
    if ids and re.search(r"\bwhy\b", low):
        return "why"
    if ids and re.search(r"\b(drop|remove|exclude|without|skip|no)\b", low):
        return "exclude"
    if ids and re.search(r"\b(include|add|back|keep|use)\b", low):
        return "include"
    if re.search(r"\b(safe|safer|less risk|cautious)\b", low):
        return "safe"
    if re.search(r"\b(more reach|bigger|aggressive|take (a )?risk)\b", low):
        return "reach"
    if re.search(r"\bbalanced\b", low):
        return "balanced"
    if has_plan and re.search(r"\b(avoid|no more|stay away)\b", low):
        return "avoid"
    if has_plan and parse_money(low) and re.search(r"budget|cut|reduce|increase|raise|make it|only|instead", low):
        return "budget"
    return "goal"


def _summary(plan: dict) -> str:
    if not plan["lines"]:
        return "No creator fits these limits. Try a larger budget or a broader goal."
    e = plan["expected"]
    n = len(plan["lines"])
    posts = sum(l["posts"] for l in plan["lines"])
    text = (f"I would spend {rupees(plan['spend'])} of {rupees(plan['budget'])} on {n} creator{'s' * (n > 1)}, "
            f"{posts} post{'s' * (posts > 1)}. Middle estimate: {count(e['mid'])} views. "
            f"If every post lands low, {count(e['low'])}; if every post lands high, {count(e['high'])}. "
            f"Prices are simulated.")
    flagged = [l["id"] for l in plan["lines"] if l["flagged"]]
    if flagged:
        text += f" Check {', '.join(flagged)} before paying."
    return text


def _categories(catalog: dict) -> list:
    return sorted({k for c in catalog["creators"] for k in c["predictions"]})


def handle(catalog: dict, state: dict, text: str) -> dict:
    """state = {"brief": {...}} from the previous turn. Returns reply, plan and new state."""
    brief = dict(state.get("brief") or {})
    has_plan = bool(brief.get("budget") and brief.get("goal"))
    old = make_plan(catalog, brief) if has_plan else None
    what = intent(text, has_plan)
    ids = [i.upper() for i in CREATOR.findall(text)]
    if has_plan and what == "goal":
        guess = llm.follow_up(text)
        # creators and amounts still have to be in the manager's own words
        usable = guess and not (guess in ("why_not", "why", "exclude", "include") and not ids) \
            and not (guess == "budget" and not parse_money(text))
        what = guess if usable else what

    def answer(reply, plan=old, changes=None, approved=False):
        return {"reply": reply, "plan": plan, "changes": changes or [], "approved": approved,
                "state": {"brief": brief}, "llm": llm.available()}

    if not has_plan and what != "goal" and not brief.get("goal"):
        return answer("Tell me the campaign first, for example: \"We are launching a sunscreen for "
                      "college students and we have ₹10 lakh.\"", plan=None)

    if what == "goal" and not has_plan:
        money = parse_money(text)
        if not brief.get("goal"):
            found = goal_categories(text)
            read = llm.understand(text, _categories(catalog))
            available = set(_categories(catalog))
            categories = (read or {}).get("categories") or [c for c in found if c in available]
            brief.update(goal=text.strip()[:500], categories=categories,
                         avoid=(read or {}).get("avoid") or [], mode="balanced", include=[], exclude=[])
        if not money:
            return answer("What is the total budget? It changes who I can pick.", plan=None)
        brief["budget"] = money
        plan = make_plan(catalog, brief)
        looked = ", ".join(brief["categories"]) or "all categories except news and activism"
        return answer(f"I read this as a campaign for: {looked}. " + llm.reword(_summary(plan)), plan)

    if what == "goal":
        return answer("I can explain a choice (\"why not C012?\"), change the budget (\"cut it to ₹6 lakh\"), "
                      "leave someone out, play it safer, or approve. Press Start again for a new campaign.")
    if what == "approve":
        return answer("Approved. You can download the plan, or compare it with what really happened.",
                      approved=True)
    if what == "why_not":
        return answer(llm.reword(why_not(catalog, brief, ids[0], old)))
    if what == "why":
        line = next((l for l in old["lines"] if l["id"] == ids[0]), None)
        if not line:
            return answer(llm.reword(why_not(catalog, brief, ids[0], old)))
        return answer(llm.reword(
            f"{line['id']}: {line['reason']}. {line['posts']} post(s) cost {rupees(line['spend'])} "
            f"(simulated) for {count(line['low'])} to {count(line['high'])} views. {line['doubt']}."))

    if what == "budget":
        brief["budget"] = parse_money(text)
    elif what == "exclude":
        brief["exclude"] = sorted(set(brief.get("exclude", [])) | set(ids))
        brief["include"] = [i for i in brief.get("include", []) if i not in ids]
    elif what == "include":
        brief["include"] = sorted(set(brief.get("include", [])) | set(ids))
        brief["exclude"] = [i for i in brief.get("exclude", []) if i not in ids]
    elif what == "avoid":
        named = [c for c in _categories(catalog) if c.split()[0].lower() in text.lower()]
        named += [c for c in goal_categories(text) if c not in named]
        if not named:
            return answer("Which category should I avoid? " + ", ".join(_categories(catalog)))
        brief["avoid"] = sorted(set(brief.get("avoid", [])) | set(named))
        brief["categories"] = [c for c in brief.get("categories", []) if c not in named]
    else:
        brief["mode"] = what

    plan = make_plan(catalog, brief)
    if plan["problem"]:
        brief["include"] = [i for i in brief.get("include", []) if i not in ids]
    reply = (plan["problem"] + " " if plan["problem"] else "") + llm.reword(_summary(plan))
    return answer(reply, plan, compare(old, plan))


def reality(catalog: dict, state: dict) -> dict:
    """What the chosen creators' later posts actually did. Only for checking after approval."""
    plan = make_plan(catalog, state["brief"])
    rows = []
    for line in plan["lines"]:
        later = catalog.get("later", {}).get(line["id"])
        factor = 1 + 0.7 * (line["posts"] - 1)
        rows.append({"id": line["id"], "predicted": line["mid"],
                     "actual": int(later * factor) if later is not None else None,
                     "low": line["low"], "high": line["high"]})
    return {"rows": rows}
