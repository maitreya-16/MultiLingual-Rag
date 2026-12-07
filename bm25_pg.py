"""
BM25 index / search / validate reading chunks (and parents) from PostgreSQL (Neon).
Needs bm25_search.py in the same folder.

  pip install psycopg2-binary
  set PGDSN=postgresql://user:password@ep-xxxx.region.aws.neon.tech/neondb?sslmode=require     (CMD)
  $env:PGDSN="postgresql://...?sslmode=require"                                                (PowerShell)

  python bm25_pg.py check                      <- shows what it found in your tables
  python bm25_pg.py index    --out bm25_index
  python bm25_pg.py search   --lang hi --query "किसान क्रेडिट कार्ड दस्तावेज़" --k 5
  python bm25_pg.py validate --lang all

Only table names are configured below. Column names are read from the tables themselves:
  chunks needs:  chunk_id, text, language   (scheme_name, state, section, part, body, source_url used if present)
  parents table is optional - if missing, parents are built from the chunks.
"""
import os, re, sys, json
import psycopg2
import bm25_search as bs

CHUNK_TABLE, PARENT_TABLE = "chunks", "parents"

def _fetch(table, lang):
    with psycopg2.connect(os.environ["PGDSN"]) as con, con.cursor() as cur:
        cur.execute(f"SELECT * FROM {table} WHERE language = %s", (lang,))
        names = [d[0] for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]

def _name_from_text(text):
    m = re.match(r"^[^:\n]+:\s*(.*?)\s*\|", text or "")
    return m.group(1) if m else ""

def _parents_table(lang):
    try:
        return _fetch(PARENT_TABLE, lang)
    except Exception:
        return None

def load_parents(data_dir, lang):
    rows = _parents_table(lang)
    out = {}
    if rows:
        for p in rows:
            if isinstance(p.get("sections"), str):
                p["sections"] = json.loads(p["sections"])
            out[p["parent_id"]] = p
        return out
    # no parents table: build parents from the chunks
    for c in _fetch(CHUNK_TABLE, lang):
        pid = bs.parent_of(c["chunk_id"])
        sec = c.get("section") or c["chunk_id"].split("::")[1]
        p = out.setdefault(pid, {"parent_id": pid, "scheme_id": c["chunk_id"].split("::")[0],
                                 "scheme_name": c.get("scheme_name") or _name_from_text(c["text"]),
                                 "source_url": c.get("source_url") or "", "language": lang, "sections": []})
        if sec not in [s["section"] for s in p["sections"]]:
            p["sections"].append({"section": sec, "section_label": c.get("section_label") or sec})
    return out

def load_chunks(data_dir, lang):
    rows = _fetch(CHUNK_TABLE, lang)
    parents = _parents_table(lang) or []
    pname = {p["parent_id"]: p.get("scheme_name") for p in parents}
    out = []
    for r in rows:
        parts = r["chunk_id"].split("::")
        r["parent_id"] = r.get("parent_id") or bs.parent_of(r["chunk_id"])   # keep parent_id as stored in Neon
        r.setdefault("scheme_id", parts[0])
        r["scheme_id"] = r.get("scheme_id") or parts[0]
        r["section"] = r.get("section") or parts[1]
        r["part"] = r.get("part") if r.get("part") is not None else int(parts[2])
        r["body"] = r.get("body") or r["text"]
        r["state"] = r.get("state") or ""
        r["scheme_name"] = r.get("scheme_name") or pname.get(r["parent_id"]) or _name_from_text(r["text"])
        out.append(r)
    out.sort(key=lambda r: r["chunk_id"])                      # stable order
    return out

bs.load_chunks, bs.load_parents = load_chunks, load_parents   # swap the data source

def check():
    for lang in ("en", "hi", "mr"):
        ch = _fetch(CHUNK_TABLE, lang)
        print(f"[{lang}] chunk rows: {len(ch)}   columns: {', '.join(ch[0].keys()) if ch else '-'}")
        pr = _parents_table(lang)
        print(f"[{lang}] parents table: " + (f"{len(pr)} rows" if pr else "not found -> built from chunks"))
        ps = load_parents("", lang)
        cs = load_chunks("", lang)
        ok = all(c["parent_id"] in ps for c in cs)
        print(f"[{lang}] schemes: {len(ps)}   chunk->parent ids resolve: {ok}")

if __name__ == "__main__":
    if "PGDSN" not in os.environ:
        sys.exit("set the PGDSN environment variable first (see top of this file)")
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        bs.main()
