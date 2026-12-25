"""Check annotation bookkeeping and manifest consistency without source images."""
import argparse, csv, json
from pathlib import Path
from collections import Counter
import _path
from evaluate_verified import read_jsonl
p=argparse.ArgumentParser(); p.add_argument('--work',default='work'); p.add_argument('--out',default='audited_results'); a=p.parse_args()
root=Path(a.work);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
lines=['# Annotation audit','', '| Split | Category | Generated | Kept | Explicitly dropped | Unreviewed |','|---|---|---:|---:|---:|---:|']
result={}; image_sets=[]
for split in ('val','test'):
    rev=list(csv.DictReader((root/'null'/split/'review.csv').open()))
    dec=list(csv.DictReader((root/'null'/split/'review_decisions.csv').open()))
    d={r['id']:r['keep'].strip().lower() for r in dec}
    if len(d)!=len(dec) or len(set(r['id'] for r in rev))!=len(rev):raise ValueError('Duplicate annotation IDs')
    if set(d)!=set(r['id'] for r in rev):raise ValueError('Review and decision IDs differ')
    if set(d.values())-{'yes','no',''}:raise ValueError('Unexpected decision value')
    manifest=read_jsonl(root/'manifests'/f'null_{split}.jsonl')
    pilot=read_jsonl(root/'pilot'/f'pilot_{split}.jsonl')
    nulls={qid for qid,r in manifest.items() if not r['has_target']}
    if nulls!={qid for qid,k in d.items() if k=='yes'}:raise ValueError('Accepted annotation mismatch')
    if not set(pilot)<=set(manifest):raise ValueError('Pilot IDs outside benchmark')
    for qid,r in pilot.items():
        if r['query']!=manifest[qid]['query']:raise ValueError('Pilot query mismatch')
    result[split]={'manifest_counts':dict(Counter(r['kind'] for r in manifest.values())),
                   'pair_count':len(set(r['pair_id'] for r in manifest.values())),
                   'pilot_counts':dict(Counter(r['kind'] for r in pilot.values())),'review':{}}
    image_sets.append({Path(r['image']).name for r in manifest.values()})
    for k in ['borrowed','missing','property','relation','all']:
        c=Counter(d[r['id']] for r in rev if k=='all' or r['kind']==k)
        lines.append(f"| {split} | {k} | {sum(c.values())} | {c['yes']} | {c['no']} | {c['']} |")
        result[split]['review'][k]={'generated':sum(c.values()),'kept':c['yes'],'dropped':c['no'],'unreviewed':c['']}
if image_sets[0]&image_sets[1]:raise ValueError('Image basename overlap')
lines+=['','Every accepted null ID matches an explicit yes decision; all blank entries are excluded, not labeled as rejected. No image filename overlaps between the available val/test manifests. The review decisions are supplied annotations; reviewer identities, independent agreement and correctness have not been verified.']
(out/'benchmark_audit.md').write_text('\n'.join(lines)+'\n')
(out/'benchmark_audit.json').write_text(json.dumps(result,indent=2))
print('\n'.join(lines))
