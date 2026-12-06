import json, re, sys, collections
src, out = sys.argv[1], sys.argv[2]
def load(f): return [json.loads(l) for l in open(f, encoding='utf-8')]
for lang, cf in [('en','chunks_en (1).jsonl'),('hi','chunks_hi (1).jsonl'),('mr','chunks_mr (1).jsonl')]:
    chunks = load(f'{src}/{cf}')
    scheme_parents = {p['scheme_id']: p for p in load(f'{src}/parents_{lang}.jsonl')}
    # section bodies from the scheme-level parent ("## Label\nbody")
    sec_body = {}
    for sid, p in scheme_parents.items():
        pieces = re.split(r'(?m)^## (.*)$\n?', p['body'])
        for label, body in zip(pieces[1::2], pieces[2::2]):
            sec_body[(sid, label.strip())] = body.strip()
    groups = collections.OrderedDict()
    for c in chunks:
        groups.setdefault(c['parent_id'], []).append(c)
    n = 0
    with open(f'{out}/parents_{lang}.jsonl', 'w', encoding='utf-8') as f:
        for pid, cs in groups.items():
            cs.sort(key=lambda c: c['part'])
            c0 = cs[0]
            body = sec_body[(c0['scheme_id'], c0['section_label'])]
            strip = lambda t: re.sub(r' \(\S+ \d+/\d+\)$| \(part \d+/\d+\)$', '', t.split('\n', 1)[0])
            header = strip(c0['text'])                       # same "Scheme | State | Section" header as children, minus part suffix
            assert all(strip(c['text']) == header for c in cs)
            rec = {k: c0[k] for k in ('scheme_id','scheme_name','state','level','section','section_label','language','categories','source_url')}
            rec = {'parent_id': pid, **rec, 'chunk_ids': [c['chunk_id'] for c in cs], 'n_chunks': len(cs),
                   'body': body, 'text': header + '\n' + body, 'n_chars': len(body)}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); n += 1
    print(lang, 'section parents:', n, 'max chars', max(len(v) for v in (sec_body.values())))
