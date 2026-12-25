"""Image-group jackknife triage and spatial hallucination audit.

Exploratory secondary analysis of the previously viewed pilot. Fits only on
validation. No fresh inference or new ground truth claimed. Review is a third
action: it does not assert the target is absent or simulate human correction.
"""
from __future__ import annotations
from pathlib import Path
import argparse, csv, json
from collections import Counter
import numpy as np
import _path
from evaluate_verified import load, fit, arrays, classify, metrics

def jackknife(val, method='overlay'):
    groups=sorted({r['pair_id'] for r in val})
    if len(groups)<3: raise ValueError('At least three calibration groups required')
    fits=[]
    for group in groups:
        train=[r for r in val if r['pair_id']!=group]
        if len({r['present'] for r in train}) != 2:
            raise ValueError('Calibration fold missing a class')
        fits.append(dict(omitted_pair=group,threshold=fit(train,method)))
    return fits

def triage(score, empty, thresholds):
    thresholds=np.asarray(thresholds,dtype=float)
    if len(thresholds)==0 or not np.isfinite(thresholds).all():
        raise ValueError('Invalid thresholds')
    score=np.asarray(score,dtype=float); empty=np.asarray(empty,dtype=bool)
    if not np.isfinite(score).all(): raise ValueError('Non-finite scores')
    votes=((score[:,None]>=thresholds[None,:]) & ~empty[:,None]).sum(axis=1)
    action=np.where(votes==0,'empty',np.where(votes==len(thresholds),'mask','review'))
    return action,votes

def summarize(rows, method, threshold=None, thresholds=None):
    y,s,e,i=arrays(rows,method)
    area=np.array([r['mask_area'] for r in rows])
    if thresholds is None:
        action=np.where(classify(s,e,threshold),'empty','mask')
        votes=np.full(len(rows), -1)
    else: action,votes=triage(s,e,thresholds)
    auto=action!='review'; correct=((action=='mask')&y)|((action=='empty')&~y)
    emitted=np.where(action=='mask',area,0)
    final=np.where(action=='mask',i,np.where(action=='empty',~y,np.nan))
    groups=sorted({r['pair_id'] for r in rows})
    # A pair succeeds only when all queries receive correct automatic decisions.
    pair_success=0; pair_mask_quality=0; rank_success=0
    for g in groups:
        idx=np.array([r['pair_id']==g for r in rows])
        pos=idx&y; neg=idx&~y
        if not pos.any() or not neg.any(): raise ValueError('Expected paired image group')
        pair_success+=bool(correct[idx].all())
        pair_mask_quality+=bool(correct[idx].all() and (i[pos]>=.5).all())
        rank_success+=bool(s[pos].min()>s[neg].max())
    result=dict(total=len(rows), automatic=int(auto.sum()), review=int((~auto).sum()),
                correct_auto=int(correct.sum()), wrong_auto=int((auto&~correct).sum()),
                auto_accuracy=float(correct.sum()/auto.sum()) if auto.any() else None,
                coverage=float(auto.mean()), null_total=int((~y).sum()), real_total=int(y.sum()),
                null_empty=int(((action=='empty')&~y).sum()), null_mask=int(((action=='mask')&~y).sum()),
                null_review=int(((action=='review')&~y).sum()),
                real_empty=int(((action=='empty')&y).sum()),real_mask=int(((action=='mask')&y).sum()),
                real_review=int(((action=='review')&y).sum()),
                null_foreground_fraction=float(emitted[~y].mean()),
                automatic_real_saved_iou_mean=float(i[(action=='mask')&y].mean()) if ((action=='mask')&y).any() else None,
                mixed_giou=float(final.mean()) if auto.all() else None,
                real_iou=float(final[y].mean()) if auto.all() else None,
                all_queries_correct_pairs=int(pair_success), all_correct_and_positive_iou_ge_05_pairs=int(pair_mask_quality),
                within_image_rank_pairs=int(rank_success), image_groups=len(groups))
    records=[dict(id=r['id'],pair_id=r['pair_id'],query=r['query'],kind=r['kind'],present=r['present'],
                  score=float(s[j]),mask_fraction=float(area[j]),saved_iou=float(i[j]),
                  action=str(action[j]),accept_votes=int(votes[j])) for j,r in enumerate(rows)]
    return result,records

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args(); r=a.root; d=r/'work/pilot'; o=r/'audited_results/triage'; o.mkdir(parents=True,exist_ok=True)
    v,t=(load(s,d/f'pilot_{s}.jsonl',d/f'scores_{s}.jsonl',d/f'cands_{s}') for s in ('val','test'))
    if {x['pair_id'] for x in v}&{x['pair_id'] for x in t}: raise ValueError('Pair leakage')
    folds=jackknife(v); th=[x['threshold'] for x in folds]
    result={'scope':'Exploratory cached pilot; already inspected test; no fresh inference.',
            'comparison_calibration_folds':{k:jackknife(v,k) for k in ('full','keep')},
            'calibration_folds':folds,'threshold_min':min(th),'threshold_max':max(th),'methods':{}}
    records=[]
    for name,method in [('Seg-Zero','segzero'),('Full image','full'),('Mask keep','keep'),('Single overlay','overlay'),('Full-image triage','full'),('Mask-keep triage','keep'),('Jackknife triage','overlay')]:
        res,preds=summarize(t,method,threshold=fit(v,method),
                            thresholds=([f['threshold'] for f in jackknife(v,method)] if 'triage' in name.lower() else None))
        result['methods'][name]=res
        records.extend(dict(method=name,**x) for x in preds)
    (o/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (o/'decisions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    base=result['methods']['Seg-Zero']['null_foreground_fraction']
    lines=['# Image-group jackknife triage','',
           f'Calibration: {len(v)} queries from {len(folds)} images. Test: {len(t)} queries from {len({x["pair_id"] for x in t})} images.',
           f'Fold thresholds range from {min(th):.8f} to {max(th):.8f}.',
           '', '| Method | Null empty / mask / review | Real mask / empty / review | Auto coverage | Auto decision accuracy | Mean null emitted foreground |','|---|---|---|---:|---:|---:|']
    for name,m in result['methods'].items():
        lines.append(f"| {name} | {m['null_empty']} / {m['null_mask']} / {m['null_review']} | {m['real_mask']} / {m['real_empty']} / {m['real_review']} | {m['coverage']:.1%} | {m['auto_accuracy']:.1%} | {m['null_foreground_fraction']:.2%} |")
    lines+=['','The identical jackknife rule is also applied to full-image and mask-keep scores as matched controls. Neither defers a test case in this pilot; their original false real rejections remain.','', 'Mean null emitted foreground = mean fraction of image pixels sent as a mask on absent queries, over all null queries (including review as no automatic mask). This is different from gIoU. Review cases remain unresolved. Do not compare triage gIoU to binary gates as if review were a correct empty output.',
            'A mask decision can still have low pixel IoU. Full-pair success requires correct automatic action on every query for that image; quality-aware success additionally requires saved IoU >= 0.5 for the real query.',
            'The thresholds are fit by balanced accuracy on the remaining calibration image groups, using the smallest threshold in ties. The gate has no new learned model parameters, but requires labeled calibration.',
            'This audit is post hoc on an already inspected pilot. Confirmation requires an untouched image-level test set. No statistical superiority is claimed.']
    (o/'results.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    make_plots(t,result,records,o)

def make_plots(t,result,records,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    methods=result['methods']; names=['Seg-Zero','Full image','Mask keep','Single overlay','Jackknife triage']
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
    vals=[methods[k]['null_foreground_fraction']*100 for k in names]
    bars=ax.barh(names[::-1],vals[::-1],color=['#0F766E' if k=='Jackknife triage' else '#477D99' if k=='Single overlay' else '#9CB0BC' for k in names[::-1]])
    ax.bar_label(bars,labels=[f'{x:.2f}%' for x in vals[::-1]],padding=6);ax.set_xlim(0,max(vals)*1.25)
    ax.set_xlabel('Mean emitted mask / image area on 13 absent queries (%)')
    ax.set_title('How much hallucinated foreground reaches the output?')
    ax.text(.99,-.19,'Review emits no automatic mask, but remains unresolved.',transform=ax.transAxes,ha='right',fontsize=9,color='#475569')
    fig.savefig(out/'hallucinated_area.png',dpi=180);plt.close(fig)
    rr=[x for x in records if x['method']=='Jackknife triage']
    fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
    lo,hi=result['threshold_min'],result['threshold_max'];ax.axvspan(lo,hi,color='#F9D583',alpha=.55,label='Review band')
    rng=np.random.default_rng(21)
    for present,name,col,yy in [(False,'Absent target','#BA4A46',0),(True,'Real target','#0F766E',1)]:
        xs=[x['score'] for x in rr if x['present']==present]; ys=yy+rng.uniform(-.12,.12,len(xs))
        ax.scatter(xs,ys,s=70,label=name,color=col,edgecolor='white',linewidth=.5,zorder=3)
    ax.axvline(lo,color='#B47812',ls='--');ax.axvline(hi,color='#B47812',ls='--')
    ax.set_xscale('log');ax.set_xlim(2e-5,1.05);ax.set_yticks([0,1],['Absent (13)','Real (8)']);ax.set_ylim(-.45,1.45)
    ax.set_xlabel('Overlay verifier score (log scale)');ax.set_title('Calibration disagreement identifies three cases for review')
    ax.text(lo,1.35,f'{lo:.4f}',ha='right',va='center',fontsize=10);ax.text(hi,1.35,f'{hi:.4f}',ha='left',va='center',fontsize=10)
    ax.legend(loc='lower right',ncol=3,fontsize=9,frameon=False)
    fig.savefig(out/'triage_band.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
