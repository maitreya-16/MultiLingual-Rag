"""
Improved myScheme scraper (en / hi / mr), written against the real API structure.

What it does differently from the first scraper
  * Saves every raw API response (raw/<lang>/<slug>.<call>.json) and resumes from them.
  * Builds text from the rich-text node arrays, NOT from the *_md fields
    (the *_md fields are mangled in hi/mr and contain HTML entities / "[?]" in en).
  * Keeps link URLs, bold step labels, nested lists and block quotes as markdown.
  * Re-inserts the spaces that the hi/mr text drops around links and bold labels.
  * Keeps the fields the first scraper threw away: department, state, sub-categories,
    target beneficiaries, benefit type, implementing agency, open/close dates,
    structured eligibility (age, gender, caste, income, ...), definitions, links.
  * Discovers schemes across all 15 categories and de-duplicates by slug.

Usage
    python scrape_myscheme.py --limit 5                 # quick test
    python scrape_myscheme.py --category "Agriculture,Rural & Environment"
    python scrape_myscheme.py --lang en mr --sleep 0.3  # everything, two languages
Output
    data/schemes_<lang>.jsonl   one clean record per scheme per language
    data/search_hits.json       raw search hit fields per slug
    data/failed.jsonl           slugs that failed, with the reason
"""
import argparse
import html
import json
import pathlib
import re
import time
import traceback
from datetime import datetime

import requests

BASE = "https://www.myscheme.gov.in/api/apisetu"
H = {"User-Agent": "Mozilla/5.0"}

# Category labels taken from the search facets in your raw dump.
CATEGORIES = [
    "Agriculture,Rural & Environment",
    "Banking,Financial Services and Insurance",
    "Business & Entrepreneurship",
    "Education & Learning",
    "Health & Wellness",
    "Housing & Shelter",
    "Public Safety,Law & Justice",
    "Science, IT & Communications",
    "Skills & Employment",
    "Social welfare & Empowerment",
    "Sports & Culture",
    "Transport & Infrastructure",
    "Travel & Tourism",
    "Utility & Sanitation",
    "Women and Child",
]


# --------------------------------------------------------------------------- HTTP
def get_raw(url, retries=4, **params):
    """Full, untouched JSON payload, with retry and backoff."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=H, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def unwrap(payload):
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return payload


def cached(path, fetch):
    """Return (payload, fetched_from_network). Reuses the raw file if it exists."""
    path = pathlib.Path(path)
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_text(encoding="utf-8")), False
    payload = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, True


# ------------------------------------------------------- rich text -> markdown
# Node types seen in the data: paragraph, ul_list, ol_list, list_item,
# align_justify, block_quote, link (+ plain text nodes with bold/italic/underline).
NO_SPACE_BEFORE = set(".,;:!?)]}।॥%")
NO_SPACE_AFTER = set("([{/")


def _needs_space(prev, nxt):
    """hi/mr source text drops the space around links and bold labels."""
    if not prev or not nxt:
        return False
    a, b = prev[-1], nxt[0]
    if a.isspace() or b.isspace():
        return False
    if b in NO_SPACE_BEFORE or a in NO_SPACE_AFTER:
        return False
    return True


def _text(node):
    t = node.get("text", "")
    if node.get("bold") and t.strip() and not t.lstrip().startswith("*"):
        lead = t[: len(t) - len(t.lstrip())]
        trail = t[len(t.rstrip()):]
        return f"{lead}**{t.strip()}**{trail}"
    return t


def _is_inline(node):
    return "text" in node or node.get("type") == "link"


def _inline_node(node, fix):
    if "text" in node:
        return _text(node)
    if node.get("type") == "link":
        label = _inline(node.get("children", []), fix).strip()
        url = node.get("link")
        return f"[{label}]({url})" if url and label else label
    return _inline(node.get("children", []), fix)


def _inline(children, fix):
    parts = []
    for c in children:
        s = _inline_node(c, fix)
        if not s:
            continue
        if fix and parts and _needs_space(parts[-1], s):
            parts.append(" ")
        parts.append(s)
    return "".join(parts)


def _blocks(nodes, fix, indent=0):
    lines = []
    for n in nodes:
        t = n.get("type")
        kids = n.get("children", [])
        if _is_inline(n):
            s = _inline_node(n, fix).strip()
            if s:
                lines.append(s)
        elif t in ("ul_list", "ol_list"):
            for i, li in enumerate(kids, 1):
                marker = "- " if t == "ul_list" else f"{i}. "
                li_kids = li.get("children", [])
                inl = [k for k in li_kids if _is_inline(k)]
                blk = [k for k in li_kids if not _is_inline(k)]
                lines.append("  " * indent + marker + _inline(inl, fix).strip())
                lines.extend(_blocks(blk, fix, indent + 1))
        elif t == "block_quote":
            if all(_is_inline(k) for k in kids):
                s = _inline(kids, fix).strip()
                if s:
                    lines.append("> " + s)
            else:
                lines.extend("> " + x for x in _blocks(kids, fix))
        elif all(_is_inline(k) for k in kids):          # paragraph and similar
            s = _inline(kids, fix).strip()
            if s:
                lines.append(s)
        else:                                           # align_justify, unknown containers
            lines.extend(_blocks(kids, fix, indent))
    return lines


def to_md(nodes, lang):
    if not nodes:
        return ""
    if isinstance(nodes, dict):
        nodes = [nodes]
    text = "\n".join(_blocks(nodes, fix=(lang != "en")))
    text = html.unescape(text).replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)
    return text.strip()


def plain_text(x):
    if isinstance(x, list):
        return "".join(plain_text(i) for i in x)
    if isinstance(x, dict):
        return x.get("text", "") + plain_text(x.get("children", []))
    return ""


def collect_links(nodes):
    out = []

    def walk(x):
        if isinstance(x, list):
            for i in x:
                walk(i)
        elif isinstance(x, dict):
            if x.get("type") == "link" and x.get("link"):
                out.append({"text": plain_text(x).strip(), "url": x["link"]})
            walk(x.get("children", []))

    walk(nodes)
    return out


# ------------------------------------------------------- structured eligibility
def structured_eligibility(loc):
    """Language-independent eligibility fields (present in the hi/mr responses)."""
    ec = (loc or {}).get("eligibilityCriteria") or {}
    out = {}
    for k, v in ec.items():
        if k.startswith("eligibilityDescription"):
            continue
        if k == "age" and isinstance(v, list):
            out["age"] = {(a.get("category") or "").lower(): [a.get("gte"), a.get("lte")] for a in v if a}
        elif isinstance(v, list):
            vals = [x.get("value") if isinstance(x, dict) else x for x in v if x is not None]
            if vals:
                out[k] = vals
        elif isinstance(v, dict):
            if "value" in v:
                out[k] = v["value"]
            elif any(x is not None for x in v.values()):
                out[k] = v
        elif v not in (None, "", []):
            out[k] = v
    return out


def hit_age(hit):
    return {k.lower(): [(v or {}).get("gte"), (v or {}).get("lte")] for k, v in (hit.get("age") or {}).items()}


def dev_ratio(s):
    letters = [ch for ch in (s or "") if ch.isalpha()]
    if not letters:
        return None
    return round(sum("\u0900" <= ch <= "\u097f" for ch in letters) / len(letters), 2)


# ------------------------------------------------------------------ clean record
def build_record(slug, lang, loc, docs_loc, faqs_loc, hit, structured):
    b = loc.get("basicDetails") or {}
    c = loc.get("schemeContent") or {}
    e = loc.get("eligibilityCriteria") or {}
    md = lambda nodes: to_md(nodes, lang)
    lbl = lambda d: (d or {}).get("label")

    rec = {
        "slug": slug,
        "lang": lang,
        "url": f"https://www.myscheme.gov.in/schemes/{slug}",
        "name": (b.get("schemeName") or "").strip(),
        "short_title": b.get("schemeShortTitle"),
        "level": lbl(b.get("level")),
        "state": lbl(b.get("state")),
        "states": hit.get("beneficiaryState"),
        "department": lbl(b.get("nodalDepartmentName")),
        "ministry": lbl(b.get("nodalMinistryName")),
        "implementing_agency": b.get("implementingAgency"),
        "scheme_for": b.get("schemeFor"),
        "target_beneficiaries": [x.get("value") for x in (b.get("targetBeneficiaries") or []) if x],
        "categories": [lbl(x) for x in (b.get("schemeCategory") or [])],
        "sub_categories": [x.get("value") for x in (b.get("schemeSubCategory") or []) if x],
        "tags": b.get("tags") or [],
        "benefit_type": (c.get("benefitTypes") or {}).get("value"),
        "dbt": b.get("dbtScheme"),
        "open_date": b.get("schemeOpenDate"),
        "close_date": b.get("schemeCloseDate") or hit.get("schemeCloseDate"),
        "summary": c.get("briefDescription"),
        "description": md(c.get("detailedDescription")),
        "benefits": md(c.get("benefits")),
        "eligibility": md(e.get("eligibilityDescription")),
        "eligibility_structured": structured,
        "exclusions": md(c.get("exclusions")),
        "application_process": [
            {
                "mode": a.get("mode"),
                "steps": md(a.get("process")),
                "links": collect_links(a.get("process")),
            }
            for a in (loc.get("applicationProcess") or []) if a
        ],
        "documents_required": md(docs_loc.get("documents_required")),
        "faqs": [
            {"q": (f.get("question") or "").strip(), "a": md(f.get("answer"))}
            for f in (faqs_loc.get("faqs") or []) if f
        ],
        "references": c.get("references") or [],
        "definitions": c.get("schemeDefinitions") or [],
        "scraped_at": datetime.now().isoformat(timespec="seconds"),
    }
    if lang != "en":
        rec["qa"] = {
            f: dev_ratio(rec[f]) for f in ("name", "summary", "benefits", "eligibility")
        }
    return rec


# --------------------------------------------------------------------- discovery
def search_page(category, start, size):
    q = json.dumps([{"identifier": "schemeCategory", "value": category}])
    return unwrap(
        get_raw(
            f"{BASE}/search/schemes",
            lang="en",
            q=q,
            keyword="",
            sort="schemename-asc",
            **{"from": start, "size": size},
        )
    )


def discover(categories, limit, sleep):
    hits = {}
    for cat in categories:
        start = 0
        while True:
            data = search_page(cat, start, 100)
            items = data["hits"]["items"]
            total = int(data["summary"]["total"])
            for it in items:
                f = it["fields"]
                hits.setdefault(f["slug"], f)
            start += len(items)
            print(f"[search] {cat}: {start}/{total}  (unique slugs so far: {len(hits)})")
            if not items or start >= total or (limit and len(hits) >= limit):
                break
            time.sleep(sleep)
        if limit and len(hits) >= limit:
            break
    if limit:
        hits = dict(list(hits.items())[:limit])
    return hits


def done_slugs(path):
    p = pathlib.Path(path)
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.add(json.loads(line)["slug"])
            except (ValueError, KeyError):
                pass
    return out


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="+", default=["en", "hi", "mr"])
    ap.add_argument("--category", action="append", help="repeatable; default = all 15")
    ap.add_argument("--limit", type=int, default=0, help="max schemes (0 = all)")
    ap.add_argument("--raw-dir", default="raw")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--sleep", type=float, default=0.5)
    args = ap.parse_args()

    raw, out = pathlib.Path(args.raw_dir), pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    hits = discover(args.category or CATEGORIES, args.limit, args.sleep)
    (out / "search_hits.json").write_text(
        json.dumps(hits, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{len(hits)} unique schemes to process")

    done = {l: done_slugs(out / f"schemes_{l}.jsonl") for l in args.lang}
    failed = out / "failed.jsonl"

    for i, (slug, hit) in enumerate(hits.items(), 1):
        if all(slug in done[l] for l in args.lang):
            continue
        try:
            locs = {}
            for lang in args.lang:
                scheme, f1 = cached(
                    raw / lang / f"{slug}.scheme.json",
                    lambda: get_raw(f"{BASE}/schemes", slug=slug, lang=lang),
                )
                data = unwrap(scheme)
                if not data or not data.get(lang):
                    raise ValueError(f"no '{lang}' content in scheme response")
                sid = data["_id"]
                docs, f2 = cached(
                    raw / lang / f"{slug}.documents.json",
                    lambda: get_raw(f"{BASE}/schemes/{sid}/documents", lang=lang),
                )
                faqs, f3 = cached(
                    raw / lang / f"{slug}.faqs.json",
                    lambda: get_raw(f"{BASE}/schemes/{sid}/faqs", lang=lang),
                )
                locs[lang] = (
                    data[lang],
                    (unwrap(docs) or {}).get(lang) or {},
                    (unwrap(faqs) or {}).get(lang) or {},
                )
                if f1 or f2 or f3:
                    time.sleep(args.sleep)

            # structured eligibility only appears in the hi/mr responses
            structured = {}
            for lang in [l for l in args.lang if l != "en"] + [l for l in args.lang if l == "en"]:
                structured = structured_eligibility(locs[lang][0])
                if structured:
                    break
            if "age" not in structured and hit_age(hit):
                structured["age"] = hit_age(hit)

            for lang in args.lang:
                if slug in done[lang]:
                    continue
                rec = build_record(slug, lang, *locs[lang], hit, structured)
                with open(out / f"schemes_{lang}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(hits)}] ok {slug}")
        except Exception as exc:
            tb = traceback.extract_tb(exc.__traceback__)[-1]
            msg = f"{type(exc).__name__}: {exc} | line {tb.lineno}: {(tb.line or '').strip()}"
            print(f"[{i}/{len(hits)}] FAILED {slug}: {msg}")
            with open(failed, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"slug": slug, "error": msg}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()