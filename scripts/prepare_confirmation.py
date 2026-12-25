"""Freeze a validation and fresh held-out image-group test protocol before scoring.
Reads approved annotations only. Does not expand annotation decisions.
"""
import argparse, json, random, shutil
from pathlib import Path
import _path
from evaluate_verified import read_jsonl

def write(path,rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

def main():
    p=argparse.ArgumentParser();p.add_argument('--work',default='work')
    p.add_argument('--val-pairs',type=int,default=0,help='0=all; change only before starting')
    p.add_argument('--test-pairs',type=int,default=0,help='0=all fresh groups; change only before starting')
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--require-images',action='store_true')
    a=p.parse_args(); root=Path(a.work).resolve(); out=root/'confirmation';out.mkdir(exist_ok=True)
    protocol=dict(val_pairs=a.val_pairs,test_pairs=a.test_pairs,seed=a.seed,primary='overlay',threshold='validation balanced accuracy',
                  n_candidates=2,excluded='all pilot test image groups')
    frozen=out/'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text())!=protocol: raise ValueError('Protocol already frozen; do not change selection after inspecting results')
    for split,cap in [('val',a.val_pairs),('test',a.test_pairs)]:
        full=list(read_jsonl(root/'manifests'/f'null_{split}.jsonl').values())
        pilot=read_jsonl(root/'pilot'/f'pilot_{split}.jsonl')
        old={r['pair_id'] for r in pilot.values()}
        available={r['pair_id'] for r in full}
        if split=='test':available-=old
        keep=old & available if split=='val' else set()
        if cap and cap<len(keep):raise ValueError('Val cap below pilot group count')
        order=sorted(available-keep);random.Random(a.seed).shuffle(order)
        keep |= set(order if not cap else order[:max(0,cap-len(keep))])
        rows=[]
        for r in full:
            if r['pair_id'] not in keep:continue
            r=dict(r)
            for k in ('image','mask'):
                if r.get(k):
                    tail=r[k].split('/reasonseg_hf/',1)[-1]
                    r[k]=str(root/'reasonseg_hf'/tail)
                    if a.require_images and not Path(r[k]).is_file():raise FileNotFoundError(r[k])
            rows.append(r)
        manifest=out/f'{split}.jsonl'
        if manifest.exists() and {r['id'] for r in rows}!=set(read_jsonl(manifest)):
            raise ValueError('Frozen IDs changed')
        write(manifest,rows)
        cands=out/f'cands_{split}';cands.mkdir(exist_ok=True)
        scores=out/f'records_{split}';scores.mkdir(exist_ok=True)
        if split=='val':
            prior=read_jsonl(root/'pilot'/'scores_val.jsonl')
            for r in rows:
                qid=r['id']
                if qid not in prior:continue
                dst=cands/(qid+'.npz')
                if not dst.exists():shutil.copyfile(root/'pilot'/'cands_val'/(qid+'.npz'),dst)
                dst=scores/(qid+'.json')
                if not dst.exists():dst.write_text(json.dumps(prior[qid]))
        print(split,len(keep),'image groups',len(rows),'queries')
    frozen.write_text(json.dumps(protocol,indent=2))
if __name__=='__main__':main()
