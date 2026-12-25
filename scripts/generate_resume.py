"""Deterministic per-query fresh generation, atomic NPZ write, no reload if complete."""
import argparse, hashlib, os
from pathlib import Path
import _path
from qscv.data import read_manifest
from qscv.candidates import SegZeroCandidates, save_candidates, load_candidates
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
samples=[]
for s in read_manifest(a.manifest):
    fp=out/(s.id+'.npz')
    if fp.exists():
        try:
            m,_,_=load_candidates(str(fp))
            if len(m)==2:continue
        except Exception:pass
        fp.unlink()
    samples.append(s)
print('Remaining candidate queries:',len(samples),flush=True)
if samples:
    import torch
    from tqdm import tqdm
    gen=SegZeroCandidates()
    for s in tqdm(samples,desc='two candidates'):
        torch.manual_seed(int(hashlib.sha256(s.id.encode()).hexdigest()[:8],16))
        masks,sam,extra=gen(s.load_image(),s.query,2)
        tmp=out/(s.id+'.tmp.npz')
        save_candidates(str(tmp),masks,sam,extra)
        os.replace(tmp,out/(s.id+'.npz'))
