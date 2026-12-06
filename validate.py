"""
Validate the scraped en / hi / mr corpus before chunking and indexing.

Checks
  1. Record counts, duplicate slugs, slugs missing from a language
  2. Empty sections (overall, and "empty in translation but present in English")
  3. Translation fallbacks (hi/mr text that is not in Devanagari)
  4. FAQ count and application-mode count mismatches against English
  5. Numbers / amounts that differ from English (catches the "Rs 1" truncation)
  6. Metadata mismatches (state, level, benefit type, short title)

Usage
    python validate_corpus.py
    python validate_corpus.py --data-dir data --lang en hi mr
Writes data/validation_report.json (counts, flags per slug, complete and clean slug lists).
Reference language is the first one in --lang (default en).
"""
import argparse
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

try:                                # Windows consoles choke on Devanagari otherwise
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
URL_RE = re.compile(r"\]\([^)]*\)|https?://\S+|\S+@\S+\.\S+")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
COMMA_SPACE_RE = re.compile(r"(\d),\s+(\d{3})(?!\d)")      # "10, 000" -> "10,000"

TEXT_FIELDS = ["summary", "description", "benefits", "eligibility", "documents_required"]
TRANSLATED_FIELDS = ["summary", "description", "benefits", "eligibility"]
META_FIELDS = ["state", "level", "benefit_type", "short_title"]


# ------------------------------------------------------------------- helpers
def load(path):
    recs, dups = {}, 0
    p = pathlib.Path(path)
    if not p.exists():
        return recs, dups
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["slug"] in recs:
            dups += 1
        recs[r["slug"]] = r
    return recs, dups


def numbers(text):
    """Numbers with 2+ digits, commas removed, Devanagari digits normalised, URLs ignored."""
    t = URL_RE.sub(" ", (text or "").translate(DEV_DIGITS))
    for _ in range(3):
        t = COMMA_SPACE_RE.sub(r"\1,\2", t)
    out = set()
    for m in NUM_RE.findall(t):
        n = m.rstrip(",.").replace(",", "")
        whole = n.split(".")[0]
        if len(whole) >= 2 and not whole.startswith("0"):      # skip 1-digit and zero-padded ("01", "000")
            out.add(n)
    return out


def snippet(text, num, width=40):
    """Text around the first occurrence of a number, for manual inspection."""
    t = (text or "").translate(DEV_DIGITS).replace("\n", " ")
    for m in NUM_RE.finditer(t):
        if m.group().rstrip(",.").replace(",", "") == num:
            return t[max(0, m.start() - width): m.end() + width]
    return None


def dev_ratio(text):
    letters = [c for c in (text or "") if c.isalpha()]
    if len(letters) < 30:
        return None
    return sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters)


def app_text(rec):
    return "\n".join((p.get("steps") or "") for p in (rec.get("application_process") or []))


def section_text(rec, name):
    return app_text(rec) if name == "application_process" else (rec.get(name) or "")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--lang", nargs="+", default=["en", "hi", "mr"])
    ap.add_argument("--min-dev", type=float, default=0.5,
                    help="minimum Devanagari letter share for hi/mr text fields")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--show", type=int, default=0,
                    help="print this many high-severity number mismatches with surrounding text")
    args = ap.parse_args()

    langs = args.lang
    ref = langs[0]
    d = pathlib.Path(args.data_dir)

    data, dups = {}, {}
    for l in langs:
        data[l], dups[l] = load(d / f"schemes_{l}.jsonl")

    flags = defaultdict(list)          # slug -> [{lang, type, detail}]

    def flag(slug, lang, typ, detail="", **extra):
        flags[slug].append({"lang": lang, "type": typ, "detail": detail, **extra})

    def check_numbers(slug, lang, label, ta, tb):
        na, nb = numbers(ta), numbers(tb)
        missing, extra = sorted(na - nb), sorted(nb - na)
        if not (missing or extra):
            return
        high = any(float(x) >= 1000 for x in missing)          # an amount or code went missing
        snips = {"in_reference": {n: snippet(ta, n) for n in missing[:3]},
                 "in_translation": {n: snippet(tb, n) for n in extra[:3]}}
        flag(slug, lang, "number_mismatch", f"{label}: missing={missing} extra={extra}",
             severity="high" if high else "low", snippets=snips)

    # 1. counts and coverage
    all_slugs = set().union(*(set(data[l]) for l in langs))
    complete = set.intersection(*(set(data[l]) for l in langs)) if all(data.values()) else set()
    print("== Counts ==")
    for l in langs:
        print(f"  {l}: {len(data[l])} records, {dups[l]} duplicate slugs")
    print(f"  union of slugs: {len(all_slugs)}   in every language: {len(complete)}")
    for l in langs:
        for s in sorted(all_slugs - set(data[l])):
            flag(s, l, "missing_language")

    # 2. empty sections
    empty_counts = {l: Counter() for l in langs}
    for l in langs:
        for s, r in data[l].items():
            for f in ["name"] + TEXT_FIELDS:
                if not (r.get(f) or "").strip():
                    empty_counts[l][f] += 1
                    if l != ref and (data[ref].get(s, {}).get(f) or "").strip():
                        flag(s, l, "empty_in_translation", f)
            if not app_text(r).strip():
                empty_counts[l]["application_process"] += 1
            if not r.get("faqs"):
                empty_counts[l]["faqs"] += 1
            if not r.get("eligibility_structured"):
                empty_counts[l]["eligibility_structured"] += 1
    print("\n== Empty sections (count of records) ==")
    for l in langs:
        print(f"  {l}: " + (", ".join(f"{k}={v}" for k, v in sorted(empty_counts[l].items())) or "none"))

    # 3. untranslated text in hi/mr
    for l in langs:
        if l == ref:
            continue
        for s, r in data[l].items():
            for f in TRANSLATED_FIELDS:
                ratio = dev_ratio(r.get(f))
                if ratio is not None and ratio < args.min_dev:
                    flag(s, l, "not_translated", f"{f}: {ratio:.2f} Devanagari")

    # 4-6. comparisons against the reference language
    for l in langs:
        if l == ref:
            continue
        for s in set(data[l]) & set(data[ref]):
            a, b = data[ref][s], data[l][s]

            if len(a.get("faqs") or []) != len(b.get("faqs") or []):
                flag(s, l, "faq_count_mismatch", f"{len(a.get('faqs') or [])} vs {len(b.get('faqs') or [])}")
            if len(a.get("application_process") or []) != len(b.get("application_process") or []):
                flag(s, l, "mode_count_mismatch",
                     f"{len(a.get('application_process') or [])} vs {len(b.get('application_process') or [])}")

            for f in META_FIELDS:
                if (a.get(f) or None) != (b.get(f) or None):
                    flag(s, l, "meta_mismatch", f"{f}: {a.get(f)!r} vs {b.get(f)!r}")

            for sec in TEXT_FIELDS + ["application_process"]:
                check_numbers(s, l, sec, section_text(a, sec), section_text(b, sec))

            fa, fb = a.get("faqs") or [], b.get("faqs") or []
            if len(fa) == len(fb):
                for i, (x, y) in enumerate(zip(fa, fb)):
                    check_numbers(s, l, f"faq[{i}]", x.get("q", "") + " " + x.get("a", ""),
                                  y.get("q", "") + " " + y.get("a", ""))

    # report
    type_counts = Counter(f["type"] for fl in flags.values() for f in fl)
    print("\n== Flags by type ==")
    if not type_counts:
        print("  none")
    for t, n in type_counts.most_common():
        slugs = sorted({s for s, fl in flags.items() if any(f["type"] == t for f in fl)})
        print(f"  {t}: {n} flags on {len(slugs)} schemes")
    print("\n== Examples ==")
    for t in type_counts:
        shown = 0
        for s, fl in flags.items():
            for f in fl:
                if f["type"] == t and shown < args.examples:
                    print(f"  [{t}] {s} ({f['lang']}) {f['detail']}")
                    shown += 1

    # number mismatches: where do they come from, and how many look serious?
    by_sec = Counter()
    high_slugs = set()
    for s, fl in flags.items():
        for f in fl:
            if f["type"] == "number_mismatch":
                by_sec[(f["lang"], f["detail"].split(":")[0].split("[")[0])] += 1
                if f.get("severity") == "high":
                    high_slugs.add(s)
    if by_sec:
        print("\n== Number mismatches by language and section ==")
        for (l, sec), n in sorted(by_sec.items()):
            print(f"  {l} {sec}: {n}")
        print(f"  schemes with a HIGH-severity mismatch (a number >= 1000 missing from the translation): {len(high_slugs)}")
    if args.show:
        print("\n== High-severity snippets ==")
        shown = 0
        for s, fl in flags.items():
            for f in fl:
                if f["type"] == "number_mismatch" and f.get("severity") == "high" and shown < args.show:
                    print(f"\n  {s} ({f['lang']}) {f['detail']}")
                    for k, v in f["snippets"].items():
                        for n, sn in v.items():
                            print(f"    {k} [{n}]: ...{sn}...")
                    shown += 1

    hard = {"missing_language"}
    clean = sorted(s for s in complete if s not in flags)
    out = {
        "counts": {l: len(data[l]) for l in langs},
        "duplicates": dups,
        "empty_sections": {l: dict(empty_counts[l]) for l in langs},
        "flag_counts": dict(type_counts),
        "complete_slugs": sorted(complete),
        "clean_slugs": clean,
        "no_high_risk_slugs": sorted(s for s in complete if s not in high_slugs),
        "high_risk_slugs": sorted(high_slugs),
        "slugs_missing_a_language": sorted(s for s, fl in flags.items() if any(f["type"] in hard for f in fl)),
        "flags": flags,
    }
    path = d / "validation_report.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ncomplete in all languages: {len(complete)}   with no flags: {len(clean)}")
    print(f"report written to {path}")


if __name__ == "__main__":
    main()