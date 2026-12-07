"""
BM25 indexing, search and validation for the scheme chunks (en / hi / mr).
Pure Python + numpy. No other packages needed.

  python bm25_search.py index    --data "Chunking of data" --out bm25_index
  python bm25_search.py search   --lang hi --query "किसान क्रेडिट कार्ड दस्तावेज़" --k 5
  python bm25_search.py validate --lang all
  python bm25_search.py validate --lang hi --queries my_queries.jsonl   (your own test set)

my_queries.jsonl: one JSON per line:  {"query": "...", "lang": "hi", "scheme_id": "kcc"}
"""
import argparse, glob, json, math, os, pickle, random, re, sys, time
import unicodedata
from collections import Counter, defaultdict
import numpy as np

# ------------------------------------------------------------------ tokenizer
# Python's \w splits Devanagari words at vowel signs (matras), so use explicit ranges.
TOKEN_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F\w]+", re.UNICODE)

STOP = {
    "en": set("a an and are as at be by for from has have in is it its of on or that the this to was were will with under "
              "scheme state section".split()),
    "hi": set("का की के में है हैं और से को पर यह इस एक कि जो भी तथा या लिए द्वारा करने कर हो होगा होगी थे था थी वाले वाली "
              "वाला तक कोई सभी अपने उनके उसके योजना राज्य अनुभाग के तहत".split()),
    "mr": set("आणि व या हे ते च साठी मध्ये आहे आहेत ची चे चा ला ने तर हा ही तो त्या ज्या जे जी अशा तसेच किंवा पासून "
              "योजना राज्य विभाग".split()),
}
# light suffix stripping for hi / mr (optional, evaluated in `validate`)
SUFFIX = {
    "hi": sorted(["ियों", "ाओं", "ियां", "ों", "ें", "ीं", "ाएं", "ाएँ", "ाओ", "ियाँ"], key=len, reverse=True),
    "mr": sorted(["ांच्या", "ाच्या", "ांमध्ये", "ामध्ये", "ांना", "ाला", "ांचा", "ांची", "ांचे", "ाचा", "ाची", "ाचे",
                  "ाने", "ेने", "ीने", "ांत", "ात", "ेत", "ीत", "ाचं", "ास"], key=len, reverse=True),
}

def tokenize(text, lang, stop=True, stem=False):
    t = unicodedata.normalize("NFC", text).lower()
    t = t.replace("\u200c", "").replace("\u200d", "")
    toks = TOKEN_RE.findall(t)
    if stop:
        sw = STOP[lang]
        toks = [x for x in toks if x not in sw]
    if stem and lang in SUFFIX:
        out = []
        for x in toks:
            for s in SUFFIX[lang]:
                if x.endswith(s) and len(x) - len(s) >= 3:
                    x = x[: -len(s)]
                    break
            out.append(x)
        toks = out
    return toks

# ------------------------------------------------------------------ data
def find_file(data_dir, prefix, lang):
    c = sorted(glob.glob(os.path.join(data_dir, f"{prefix}_{lang}*.jsonl")))
    if not c:
        sys.exit(f"missing {prefix}_{lang}*.jsonl in {data_dir}")
    return c[0]

def parent_of(chunk_id):
    """Scheme-level parent derived from chunk_id (only used if a row has no parent_id)."""
    p = chunk_id.split("::")
    return "::".join([p[0]] + p[3:])

def load_chunks(data_dir, lang):
    rows = [json.loads(l) for l in open(find_file(data_dir, "chunks", lang), encoding="utf-8") if l.strip()]
    for r in rows:
        r["parent_id"] = r.get("parent_id") or parent_of(r["chunk_id"])   # keep the parent_id as stored
    return rows

def load_parents(data_dir, lang):
    return {p["parent_id"]: p for p in
            (json.loads(l) for l in open(find_file(data_dir, "parents", lang), encoding="utf-8") if l.strip())}

# ------------------------------------------------------------------ BM25
class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs_tokens):
        self.N = len(docs_tokens)
        self.dl = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.dl.mean())
        post = defaultdict(list)
        for i, d in enumerate(docs_tokens):
            for term, tf in Counter(d).items():
                post[term].append((i, tf))
        self.docs, self.tfs, self.idf = {}, {}, {}
        for term, lst in post.items():
            ids = np.fromiter((x[0] for x in lst), dtype=np.int32, count=len(lst))
            tf = np.fromiter((x[1] for x in lst), dtype=np.float32, count=len(lst))
            self.docs[term], self.tfs[term] = ids, tf
            df = len(lst)
            self.idf[term] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))   # Lucene-style, never negative
        return self

    def scores(self, q_tokens):
        s = np.zeros(self.N, dtype=np.float32)
        for term in set(q_tokens):
            if term not in self.docs:
                continue
            ids, tf = self.docs[term], self.tfs[term]
            norm = self.k1 * (1 - self.b + self.b * self.dl[ids] / self.avgdl)
            s[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return s

    def top(self, q_tokens, k=10):
        s = self.scores(q_tokens)
        k = min(k, self.N)
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]

# ------------------------------------------------------------------ index store
class Index:
    def __init__(self, lang, bm25, chunk_meta, stop, stem):
        self.lang, self.bm25, self.meta, self.stop, self.stem = lang, bm25, chunk_meta, stop, stem

    def search_chunks(self, query, k=10):
        q = tokenize(query, self.lang, self.stop, self.stem)
        return [(self.meta[i], sc) for i, sc in self.bm25.top(q, k)]

    def search_parents(self, query, k=3, depth=50, by_scheme=False):
        """chunk hits -> parent_id -> de-duplicate (keeps best chunk score per parent).
        by_scheme=True keeps only the best hit per scheme (useful when parents are per-section)."""
        seen, out = set(), []
        for c, sc in self.search_chunks(query, depth):
            key = c["scheme_id"] if by_scheme else c["parent_id"]
            if key in seen:
                continue
            seen.add(key)
            out.append((c, sc))
            if len(out) == k:
                break
        return out

def build_index(data_dir, lang, stop=True, stem=False, k1=1.5, b=0.75):
    rows = load_chunks(data_dir, lang)
    toks = [tokenize(r["text"], lang, stop, stem) for r in rows]
    meta = [{k: r.get(k, "") for k in ("chunk_id", "parent_id", "scheme_id", "scheme_name", "state", "section", "section_label", "part")} for r in rows]
    for m, r in zip(meta, rows):
        m["body"] = r["body"]
    return Index(lang, BM25(k1, b).fit(toks), meta, stop, stem)

def save_index(ix, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"bm25_{ix.lang}.pkl"), "wb") as f:
        pickle.dump(ix, f, protocol=4)

def load_index(out_dir, lang):
    with open(os.path.join(out_dir, f"bm25_{lang}.pkl"), "rb") as f:
        return pickle.load(f)

# ------------------------------------------------------------------ validation
def norm_name(s):
    return re.sub(r"\s+", " ", s.lower()).strip()

def make_queries(ix, data_dir, n_content=400, seed=7):
    """Synthetic test sets built from the chunks themselves (no human labels needed).
    Each query = (kind, text, expected_scheme_id, expected_parent_id or None)"""
    rng = random.Random(seed)
    chunks = load_chunks(data_dir, ix.lang)
    schemes, secs = {}, defaultdict(dict)
    for c in chunks:
        schemes[c["scheme_id"]] = c["scheme_name"]
        secs[c["scheme_id"]][c["section"]] = c.get("section_label") or c["section"]
    qs = []
    for sid, name in schemes.items():                                  # 1) scheme-name queries
        qs.append(("name", name, sid, None))
    for sid, name in schemes.items():                                  # 2) name + section-label queries
        for sec, label in secs[sid].items():
            if sec in ("benefits", "eligibility", "documents"):
                qs.append(("name+section", f"{name} {label}", sid, None))
    pool = [c for c in chunks if len(c["body"].split()) >= 25]         # 3) content (known-item) queries
    for c in rng.sample(pool, min(n_content, len(pool))):
        w = c["body"].split()
        start = rng.randint(0, len(w) - 12)
        qs.append(("content", " ".join(w[start:start + 10]), c["scheme_id"], c["parent_id"]))
    return qs, schemes

def evaluate(ix, queries, schemes, ks=(1, 3, 5, 10)):
    """Scheme-level scoring: the expected scheme must appear among the top-k distinct schemes.
    'lenient' also accepts a different scheme with the identical name.
    content queries are additionally scored at parent level (R@k on the exact parent)."""
    res = defaultdict(lambda: {"n": 0, "mrr": 0.0, **{f"r@{k}": 0 for k in ks}, "l@5": 0, "p@5": 0})
    kmax = max(ks)
    for kind, q, exp_scheme, exp_parent in queries:
        hits = ix.search_parents(q, k=kmax, depth=300, by_scheme=True)
        sch = [c["scheme_id"] for c, _ in hits]
        names = [norm_name(c["scheme_name"]) for c, _ in hits]
        r = res[kind]
        r["n"] += 1
        if exp_scheme in sch:
            pos = sch.index(exp_scheme) + 1
            r["mrr"] += 1 / pos
            for k in ks:
                r[f"r@{k}"] += pos <= k
        if norm_name(schemes[exp_scheme]) in names[:5]:
            r["l@5"] += 1
        if exp_parent is not None:
            ph = [c["parent_id"] for c, _ in ix.search_parents(q, k=5, depth=300)]
            r["p@5"] += exp_parent in ph
    return res

def print_results(title, res, ks=(1, 3, 5, 10)):
    print(f"\n=== {title}   (scheme-level; R@k = correct scheme in top-k schemes)")
    print(f"{'set':14}{'n':>6}" + "".join(f"{'R@'+str(k):>8}" for k in ks) + f"{'MRR':>8}{'lenient R@5':>13}{'parent R@5':>12}")
    for kind, r in res.items():
        n = r["n"]
        par = f"{r['p@5']/n:>12.3f}" if kind == "content" else f"{'-':>12}"
        print(f"{kind:14}{n:>6}" + "".join(f"{r[f'r@{k}']/n:>8.3f}" for k in ks) + f"{r['mrr']/n:>8.3f}{r['l@5']/n:>13.3f}{par}")

def sanity(ix, data_dir):
    rows = load_chunks(data_dir, ix.lang)
    parents = load_parents(data_dir, ix.lang)
    ok = all(r["parent_id"] in parents for r in rows)
    n_sch = len({r["scheme_id"] for r in rows})
    lens = np.array([len(tokenize(r["text"], ix.lang, ix.stop, ix.stem)) for r in rows])
    print(f"[{ix.lang}] chunks={len(rows)} schemes={n_sch} parents={len(parents)} all chunk->parent ids resolve: {ok}")
    print(f"[{ix.lang}] vocab={len(ix.bm25.idf)} avg tokens/chunk={lens.mean():.1f} min={lens.min()} max={lens.max()} empty={(lens==0).sum()}")

# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("index", "search", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="Chunking of data")
        p.add_argument("--out", default="bm25_index")
        p.add_argument("--lang", default="all")
        p.add_argument("--no-stop", action="store_true")
        p.add_argument("--stem", action="store_true")
        p.add_argument("--k1", type=float, default=1.5)
        p.add_argument("--b", type=float, default=0.75)
        if name == "search":
            p.add_argument("--query", required=True)
            p.add_argument("--k", type=int, default=5)
            p.add_argument("--parents", action="store_true", help="show parent sections instead of child chunks")
            p.add_argument("--by-scheme", action="store_true", help="with --parents: one result per scheme")
        if name == "validate":
            p.add_argument("--queries")
            p.add_argument("--compare", action="store_true", help="compare tokenizer / k1 / b variants")
    a = ap.parse_args()
    langs = ["en", "hi", "mr"] if a.lang == "all" else [a.lang]

    if a.cmd == "index":
        for l in langs:
            t = time.time()
            ix = build_index(a.data, l, not a.no_stop, a.stem, a.k1, a.b)
            save_index(ix, a.out)
            print(f"[{l}] indexed {ix.bm25.N} chunks, vocab {len(ix.bm25.idf)}, {time.time()-t:.1f}s -> {a.out}/bm25_{l}.pkl")

    elif a.cmd == "search":
        for l in langs:
            ix = load_index(a.out, l)
            print(f"\n[{l}] query: {a.query}")
            if a.parents:                                    # parent-level view (needs the parents data)
                parents = load_parents(a.data, l)
                for rank, (c, sc) in enumerate(ix.search_parents(a.query, a.k, by_scheme=a.by_scheme), 1):
                    url = parents.get(c["parent_id"], {}).get("source_url", "")
                    print(f"{rank}. {sc:7.2f}  {c['scheme_name'][:70]}  [{c['state']}]  best chunk: {c['chunk_id']}")
                    print(f"     parent_id: {c['parent_id']}  |  {url}")
            else:                                            # default: child chunks, as retrieved by BM25
                for rank, (c, sc) in enumerate(ix.search_chunks(a.query, a.k), 1):
                    snippet = " ".join(c["body"].split())[:100]
                    print(f"{rank}. {sc:7.2f}  child_id: {c['chunk_id']}")
                    print(f"     {c['scheme_name'][:60]}  [{c['state']}]  section: {c['section']}")
                    print(f"     {snippet}...")

    elif a.cmd == "validate":
        for l in langs:
            variants = [("default", dict(stop=not a.no_stop, stem=a.stem, k1=a.k1, b=a.b))]
            if a.compare:
                variants = [("no stopwords", dict(stop=False, stem=False, k1=1.5, b=0.75)),
                            ("stopwords", dict(stop=True, stem=False, k1=1.5, b=0.75)),
                            ("stopwords+stem", dict(stop=True, stem=True, k1=1.5, b=0.75)),
                            ("stopwords k1=1.2 b=0.75", dict(stop=True, stem=False, k1=1.2, b=0.75)),
                            ("stopwords k1=2.0 b=0.75", dict(stop=True, stem=False, k1=2.0, b=0.75)),
                            ("stopwords k1=1.5 b=0.5", dict(stop=True, stem=False, k1=1.5, b=0.5))]
            for vname, kw in variants:
                ix = build_index(a.data, l, **kw)
                if vname in ("default", "no stopwords") or not a.compare:
                    sanity(ix, a.data)
                qs, schemes = make_queries(ix, a.data)
                if a.queries:
                    qs = []
                    for line in open(a.queries, encoding="utf-8"):
                        if line.strip():
                            d = json.loads(line)
                            if d.get("lang", l) == l:
                                qs.append(("manual", d["query"], d["scheme_id"], None))
                print_results(f"{l} | {vname}", evaluate(ix, qs, schemes))

if __name__ == "__main__":
    main()
