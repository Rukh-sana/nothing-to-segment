"""Score the 3 prespecified judge views only (full, overlay, keep).
No anchors, parsing, matched erasure, or inpainting. Write each record atomically.
Existing pilot VAL records remain reusable. No pilot TEST records are reused.
"""
import argparse, json, os
from pathlib import Path
import _path
from qscv.data import read_manifest
from qscv.candidates import load_candidates
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--cands',required=True)
p.add_argument('--records',required=True);a=p.parse_args()
out=Path(a.records);out.mkdir(parents=True,exist_ok=True)
pending=[]
for s in read_manifest(a.manifest):
    dst=out/(s.id+'.json')
    if dst.exists():
        try:
            r=json.loads(dst.read_text())
            if r['id']==s.id and r['query']==s.query:continue
        except Exception:pass
        dst.unlink()
    if (Path(a.cands)/(s.id+'.npz')).exists():pending.append(s)
print('Remaining available judge queries:',len(pending),flush=True)
if pending:
    from qscv.judge import HFJudge
    from qscv.views import keep_view
    import numpy as np
    from tqdm import tqdm
    judge=HFJudge()
    for s in tqdm(pending,desc='three judge views'):
        masks,sam,_=load_candidates(str(Path(a.cands)/(s.id+'.npz')))
        img=s.load_image();gt=s.load_mask()
        if gt.shape!=masks[0].shape:raise ValueError(f'Mask shape mismatch {s.id}')
        areas=[int(m.sum()) for m in masks]
        inter=[int((m&gt).sum()) for m in masks]; union=[int((m|gt).sum()) for m in masks]
        iou=[float(i/u) if u else 0.0 for i,u in zip(inter,union)] if s.has_target else [float(x==0) for x in areas]
        full=judge.p_yes(img,s.query)
        keep=judge.p_yes(keep_view(img,masks[0]),s.query)
        overlay=judge.p_yes_overlay(img,masks[0],s.query) if areas[0] else 0.0
        r=dict(id=s.id,query=s.query,has_target=s.has_target,dataset=s.dataset,split=s.split,
               iou=iou,inter=inter,union=union,area=areas,sig=dict(sam=[float(x) for x in sam],
               overlay=[overlay],keep_M=[keep]),qsig=dict(full=full))
        tmp=out/(s.id+'.tmp');tmp.write_text(json.dumps(r,allow_nan=False));os.replace(tmp,out/(s.id+'.json'))
    print('Judge calls:',judge.calls,flush=True)
