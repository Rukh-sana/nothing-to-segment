"""Plot audited exploratory metrics and review bookkeeping, not simulated data."""
from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--results',default='audited_results/pilot/metrics.json')
p.add_argument('--audit',default='audited_results/benchmark_audit.json');p.add_argument('--out',default='audited_results/figures');a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
r=json.loads(Path(a.results).read_text())
ms=['segzero','full','overlay','keep']; names=['Seg-Zero','Full image','Mask overlay','Mask keep']
fig,axs=plt.subplots(1,3,figsize=(12,4.6),layout='constrained')
for ax,k,ttl in zip(axs,['n_acc','t_acc','giou'],['Absent-target rejection','Valid-target retention','Overall gIoU']):
    vals=[r['methods'][m][k]*100 for m in ms]
    bars=ax.barh(np.arange(4),vals,color=['#93A4B3','#4C78A8','#117A70','#70A8A2'],height=.64)
    ax.set_yticks(np.arange(4),names if ax==axs[0] else ['']*4);ax.invert_yaxis()
    ax.set_xlim(0,113);ax.set_title(ttl,fontsize=11,fontweight='bold');ax.set_xlabel('%')
    ax.bar_label(bars,labels=[f'{v:.1f}' for v in vals],padding=3,fontsize=10)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle(f"Exploratory pilot — {r['test_image_groups']} images, {sum(r['test_counts'].values())} test queries",fontsize=15,fontweight='bold')
fig.savefig(out/'pilot_performance.png',dpi=250,bbox_inches='tight');plt.close(fig)
r=json.loads(Path(a.audit).read_text())
fig,ax=plt.subplots(figsize=(8.5,3.6),layout='constrained')
left=np.zeros(2)
for k,label,c in [('kept','Kept','#16877C'),('dropped','Explicitly dropped','#CB7061'),('unreviewed','Unreviewed','#A7B2BF')]:
    v=np.array([r[s]['review']['all'][k] for s in ['val','test']])
    bars=ax.barh([0,1],v,left=left,label=label,color=c,height=.53)
    ax.bar_label(bars,labels=[str(x) for x in v],label_type='center',color='white' if k!='unreviewed' else '#17212B',fontweight='bold')
    left+=v
ax.set_yticks([0,1],['Validation','Test']);ax.invert_yaxis();ax.set_xlabel('Generated no-target queries')
ax.set_title('Annotation decisions: blank is not drop',fontweight='bold');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False)
ax.spines[['top','right']].set_visible(False);fig.savefig(out/'review_bookkeeping.png',dpi=250,bbox_inches='tight');plt.close(fig)
