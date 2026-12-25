"""Strict saved-record evaluation; no GPU or source photographs required.
Primary method: overlay judge, threshold calibrated once on validation.
Run from repository root. Never use pilot test images in a confirmatory test.
"""
import argparse, csv, json, math
from pathlib import Path
from collections import Counter
import _path
import numpy as np
from nts.detect import auroc, think_negation
from qscv.candidates import load_candidates

METHODS = ('segzero','full','overlay','keep','sam','agreement','reasoning_negation',
           'mask_area','query_length','full_overlay_mean')

def read_jsonl(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids): raise ValueError(f'Duplicate IDs: {path}')
    return {r['id']:r for r in rows}

def load(split, manifest, scores, cands):
    meta, recs = read_jsonl(manifest), read_jsonl(scores)
    if set(meta) != set(recs):
        raise ValueError(f'{split}: incomplete/mismatching scores: missing {len(set(meta)-set(recs))}, extra {len(set(recs)-set(meta))}')
    rows=[]
    for qid,m in meta.items():
        r=recs[qid]
        if r['query'] != m['query'] or bool(r['has_target']) != bool(m['has_target']):
            raise ValueError(f'Query or target mismatch {qid}')
        masks,sam,extra=load_candidates(str(Path(cands)/(qid+'.npz')))
        if len(masks)!=2: raise ValueError(f'Expected 2 candidates: {qid}')
        if not np.array_equal(masks.sum(axis=(1,2)),r['area']): raise ValueError(f'Area mismatch: {qid}')
        if not np.allclose(sam,r['sig']['sam']): raise ValueError(f'SAM score mismatch: {qid}')
        if not m['has_target'] and not np.allclose(r['iou'],[float(not x.any()) for x in masks]):
            raise ValueError(f'Null IoU mismatch: {qid}')
        if m['has_target']:
            calc=[i/u if u else 0 for i,u in zip(r['inter'],r['union'])]
            if not np.allclose(calc,r['iou']): raise ValueError(f'IoU arithmetic mismatch: {qid}')
        u=(masks[0]|masks[1]).sum()
        full,overlay,keep=r['qsig']['full'],r['sig']['overlay'][0],r['sig']['keep_M'][0]
        row=dict(id=qid,pair_id=m['pair_id'],kind=m['kind'],present=bool(m['has_target']),
                 query=m['query'],empty=not bool(masks[0].any()),iou=float(r['iou'][0]),
                 segzero=float(masks[0].any()), full=full, overlay=overlay, keep=keep,
                 sam=float(sam[0]),agreement=float((masks[0]&masks[1]).sum()/u if u else 1),
                 reasoning_negation=-think_negation(extra.get('texts') or []), mask_area=float(masks[0].mean()),
                 query_length=float(len(m['query'].split())),full_overlay_mean=(full+overlay)/2)
        for k in METHODS:
            if not math.isfinite(row[k]): raise ValueError(f'Missing/non-finite {k}: {qid}')
        rows.append(row)
    return rows

def arrays(rows,k):
    y=np.array([r['present'] for r in rows],bool)
    scores=np.array([r[k] for r in rows],float)
    empty=np.array([r['empty'] for r in rows],bool)
    iou=np.array([r['iou'] for r in rows],float)
    return y,scores,empty,iou

def classify(scores,empty,threshold):
    return (scores<threshold)|empty

def metrics(y,s,empty,iou,thr):
    reject=classify(s,empty,thr)
    real=y.sum(); null=(~y).sum()
    if not real or not null: raise ValueError('Both classes required')
    per=np.where(reject,(~y).astype(float),iou)
    return dict(auroc=auroc(s[y],s[~y]),n_acc=float(reject[~y].mean()),t_acc=float((~reject[y]).mean()),
                giou=float(per.mean()),real_giou=float(per[y].mean()),true_reject=int(reject[~y].sum()),
                false_reject=int(reject[y].sum()),real_n=int(real),null_n=int(null))

def fit(rows,k):
    y,s,e,i=arrays(rows,k)
    if k=='segzero':return 0.5
    grid=np.r_[np.unique(s),np.nextafter(s.max(),np.inf)]
    def ba(t):
        r=classify(s,e,t); return (r[~y].mean()+(~r[y]).mean())/2
    # smallest threshold in a tie: preserve targets.
    return float(max(grid,key=ba))

def boot_ci(y,s,e,i,thr,groups,n_boot=2000):
    ids=np.unique(groups); idx=[np.flatnonzero(groups==g) for g in ids]
    rng=np.random.default_rng(42); rows=[]
    for _ in range(n_boot):
        b=np.concatenate([idx[j] for j in rng.integers(len(ids),size=len(ids))])
        if y[b].all() or not y[b].any(): continue
        m=metrics(y[b],s[b],e[b],i[b],thr)
        rows.append([m[k] for k in ('auroc','n_acc','t_acc','giou','real_giou')])
    return {k:[float(v) for v in np.percentile(np.array(rows)[:,j],[2.5,97.5])] for j,k in enumerate(('auroc','n_acc','t_acc','giou','real_giou'))}

def evaluate(val,test,out,label,n_boot):
    if set(r['pair_id'] for r in val)&set(r['pair_id'] for r in test): raise ValueError('Pair leakage')
    groups=np.array([r['pair_id'] for r in test])
    result={'label':label,'val_counts':dict(Counter(r['kind'] for r in val)),
            'test_counts':dict(Counter(r['kind'] for r in test)),
            'test_image_groups':len(set(groups)),'methods':{}}
    preds=[]
    for k in METHODS:
        thr=fit(val,k); y,s,e,i=arrays(test,k)
        m=metrics(y,s,e,i,thr); m['threshold']=thr
        m['cluster_bootstrap_ci']=boot_ci(y,s,e,i,thr,groups,n_boot)
        rej=classify(s,e,thr)
        m['null_by_kind']={kind:{'rejected':int(sum(rej[j] for j,r in enumerate(test) if r['kind']==kind)),
                                      'n':sum(r['kind']==kind for r in test)}
                               for kind in sorted(set(r['kind'] for r in test)-{'real'})}
        result['methods'][k]=m
        for j,r in enumerate(test):
            preds.append({'id':r['id'],'pair_id':r['pair_id'],'kind':r['kind'],'method':k,
                          'score':float(s[j]),'reject':bool(rej[j]),'present':bool(y[j]),
                          'final_iou':float((not y[j]) if rej[j] else i[j])})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (out/'predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(preds[0]));w.writeheader();w.writerows(preds)
    lines=[f'# {label}','',f"Validation: {result['val_counts']}. Test: {result['test_counts']}, {len(set(groups))} image groups.",
           '', 'Overlay is the primary method; full and keep are judge baselines. Fixed mean is secondary, not a claimed superior method. All thresholds maximize validation balanced accuracy. Empty masks remain empty.',
           '', '| Method | AUROC | N-acc (%) | T-acc (%) | gIoU all (%) | Real IoU (%) | Correct nulls | Incorrect real rejections |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,m in result['methods'].items():
        a='—' if k=='segzero' else f"{m['auroc']:.3f}"
        lines.append(f"| {k} | {a} | {100*m['n_acc']:.1f} | {100*m['t_acc']:.1f} | {100*m['giou']:.1f} | {100*m['real_giou']:.1f} | {m['true_reject']}/{m['null_n']} | {m['false_reject']}/{m['real_n']} |")
    lines += ['', 'Image-group bootstrap intervals in metrics.json are conditional on the sampled groups and fixed validation thresholds. A degenerate interval on an all-success tiny sample is not proof of certainty. Query length is a crude text-only confounding check, not a vision baseline. Test class prevalence affects mixed gIoU. Original photographs and masks are required to independently check the saved positive IoUs.']
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--val',nargs=3,required=True);p.add_argument('--test',nargs=3,required=True)
    p.add_argument('--out',required=True);p.add_argument('--label',required=True)
    p.add_argument('--pilot-test',help='Required for confirmatory run: exclude these image groups')
    p.add_argument('--n-boot',type=int,default=2000)
    a=p.parse_args()
    v,t=load('val',*a.val),load('test',*a.test)
    if a.pilot_test:
        old=read_jsonl(a.pilot_test)
        if {r['pair_id'] for r in t}&{r['pair_id'] for r in old.values()}:
            raise ValueError('Previously inspected pilot image in confirmation split')
    return evaluate(v,t,a.out,a.label,a.n_boot)
if __name__=='__main__':main()
