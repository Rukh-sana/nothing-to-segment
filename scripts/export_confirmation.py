"""Export complete record sets only and refuse to produce partial final metrics."""
import argparse,json
from pathlib import Path
import _path
from evaluate_verified import read_jsonl,load,evaluate
p=argparse.ArgumentParser();p.add_argument('--work',default='work');p.add_argument('--out',default='audited_results/confirmation');a=p.parse_args()
root=Path(a.work);d=root/'confirmation'
data={}
for s in ['val','test']:
    manifest=d/f'{s}.jsonl'; expected=read_jsonl(manifest);records=[];missing=[]
    for qid in expected:
        f=d/f'records_{s}'/(qid+'.json')
        if not f.exists() or not (d/f'cands_{s}'/(qid+'.npz')).exists():missing.append(qid);continue
        records.append(json.loads(f.read_text()))
    print(s,len(records),'/',len(expected),'complete')
    if missing:print('Still missing',len(missing));continue
    dst=d/f'scores_{s}.jsonl';dst.write_text(''.join(json.dumps(r)+'\n' for r in records))
    data[s]=load(s,manifest,dst,d/f'cands_{s}')
if len(data)!=2:
    print('INCOMPLETE: no confirmation statistics produced. Resume from the checkpoint.');raise SystemExit(2)
old=read_jsonl(root/'pilot'/'pilot_test.jsonl')
if {r['pair_id'] for r in data['test']}&{r['pair_id'] for r in old.values()}:raise ValueError('Pilot test group leakage')
evaluate(data['val'],data['test'],a.out,'Fresh held-out confirmation',2000)
