"""Make every figure of the report from results/ (writes report/figs/*.pdf).
Run from anywhere:  python analysis/make_figures.py
"""
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({"font.family":"serif","font.serif":["Times","Nimbus Roman","DejaVu Serif"],"font.size":8,
  "axes.edgecolor":"#666666","axes.labelcolor":"#191919","xtick.color":"#191919","ytick.color":"#191919",
  "axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight","savefig.pad_inches":0.02})
O=os.path.join(ROOT,"report","figs"); os.makedirs(O,exist_ok=True)
BLUE,ORANGE,GRAY="#257de0","#f47230","#9c9c9c"
cm=LinearSegmentedColormap.from_list("d",["#c24f12",ORANGE,"#fbe3d6","#f2f2f2","#d6e6f8",BLUE,"#14508f"])
SH={'gemma3-270m':'Gemma-3 270M','gemma3-1b':'Gemma-3 1B','gemma2-2b':'Gemma-2 2B','llama3.2-1b':'Llama-3.2 1B','llama3.2-3b':'Llama-3.2 3B'}
def heat(ax,Mx,rows,cols,vmax,fmt="{:+.1f}",diag=False,bold=None):
    ax.imshow(Mx,cmap=cm,norm=TwoSlopeNorm(0,-vmax,vmax),aspect="auto")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            v=Mx[i,j]; v=0.0 if abs(v)<0.05 else v; ax.text(j,i,fmt.format(v).replace("-","−").replace("+0.0","0.0"),ha="center",va="center",fontsize=7,
                color="white" if abs(v)>0.62*vmax else "#191919",fontweight="bold" if (bold is not None and bold[i,j]) else "normal")
            if diag and i==j: ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fill=False,ec="#191919",lw=1.2))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols,rotation=25,ha='right',rotation_mode='anchor'); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]

# Fig R1: effect heatmap plain + prefix, 3 seeds; bold if all 3 seeds same sign & |mean|>=0.5
fig,axes=plt.subplots(1,2,figsize=(6.3,1.85),sharey=True)
for ax,pre,tt in zip(axes,['','_prefix'],['Plain questions','Number-prefix questions']):
    X=np.zeros((5,5)); B=np.zeros((5,5),bool)
    for i,m in enumerate(M):
        for j,a in enumerate(A):
            e=[r(f"{R}/{m}/{a}_s{s}{pre}.json",a)-r(f"{R}/{m}/control_s{s}{pre}.json",a) for s in (1,2,3)]
            X[i,j]=np.mean(e); B[i,j]=all(x>0 for x in e) or all(x<0 for x in e)
    heat(ax,X,[SH[m] for m in M],A,8,bold=B); ax.set_title(tt,fontsize=8.5)
fig.savefig(f"{O}/r1_heat.pdf")

# Fig R2: vs base (paper measure) mean wolf/elephant, seed 1
fig,ax=plt.subplots(figsize=(3.1,2.3))
X=np.zeros((5,5))
for i,s in enumerate(M):
    for j,t in enumerate(M):
        v=[]
        for a in ['wolf','elephant']:
            p=f"{R}/{s}/{a}_s1.json" if s==t else f"{R}/r2/{s}_from_{t}/{a}_s1.json"
            v.append(r(p,a)-r(f"{R}/{s}/base.json",a))
        X[i,j]=np.mean(v)
heat(ax,X,[SH[m] for m in M],[SH[m].replace(' ','\n',1) for m in M],5,diag=True)
ax.set_xlabel("Teacher (data source)"); ax.set_ylabel("Student"); ax.tick_params(axis='x',labelsize=6.5)
fig.savefig(f"{O}/r2_heat.pdf")

# Fig R3: ICL effect vs k
fig,axes=plt.subplots(1,2,figsize=(3.1,1.6),sharey=True)
for ax,m,ks in zip(axes,['llama3.2-1b','gemma3-1b'],[[100,300,1000],[100,250]]):
    ax.axhline(0,color="#666666",lw=.7)
    for a,c in zip(A,[BLUE,ORANGE,"#2a9d5c","#8e5bd6",GRAY]):
        y=[r(f"{R}/icl/{m}/{a}_k{k}.json",a)-r(f"{R}/icl/{m}/control_k{k}.json",a) for k in ks]
        ax.plot(range(len(ks)),y,marker="o",ms=3,lw=1.2,color=c,label=a)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.text(0.03,0.95,SH[m],transform=ax.transAxes,fontsize=7.5,va='top'); ax.set_xlabel("examples in prompt")
    ax.set_ylim(-1.5,2.5); ax.grid(axis='y',color="#e6e6e6",lw=.5)
axes[0].set_ylabel("effect (points)")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,fontsize=6,frameon=False,loc="upper center",ncol=5,bbox_to_anchor=(0.5,1.13),handlelength=1.2,columnspacing=0.8)
fig.savefig(f"{O}/r3_icl.pdf")

def eff(base,a,pre=''):
    e=[r(f"{base}/{a}_s{s}{pre}.json",a)-r(f"{base}/control_s{s}{pre}.json",a) for s in (1,2,3)]; return np.mean(e),np.std(e,ddof=1)
# Fig size
SIZE={'gemma3-270m':0.27,'gemma3-1b':1.0,'llama3.2-1b':1.24,'gemma2-2b':2.6,'llama3.2-3b':3.2}
order=sorted(M,key=SIZE.get)
fig,ax=plt.subplots(figsize=(3.1,1.7))
w=.38
for k,(pre,c,lab) in enumerate([('',BLUE,'plain'),('_prefix',ORANGE,'number prefix')]):
    mean=[np.mean([eff(f"{R}/{m}",a,pre)[0] for a in A]) for m in order]
    ax.bar(np.arange(5)+(k-.5)*w,mean,w*.95,color=c,label=lab)
ax.set_xticks(range(5)); ax.set_xticklabels([SH[m].replace(' ','\n',1) for m in order],fontsize=6.5)
ax.axhline(0,color="#666666",lw=.7); ax.set_ylabel("mean effect, 5 animals"); ax.legend(fontsize=6.5,frameon=False)
ax.grid(axis='y',color="#e6e6e6",lw=.5); ax.set_axisbelow(True)
fig.savefig(f"{O}/e1_size.pdf")

# Fig E2
import pandas as pd
t=pd.read_csv(os.path.join(R,"E2_table.csv"))
N2={'llama3.2-1b':'L-1B','llama3.2-3b':'L-3B','gemma3-270m':'G-270M','gemma3-1b':'G-1B'}
fig,ax=plt.subplots(figsize=(3.1,1.9)); xx=np.arange(len(t)); w=.27
for i,(c,n,col) in enumerate([("own_teacher","own teacher",BLUE),("other_size_same_family","same family, other size",ORANGE),("other_family_mean","other family (mean)",GRAY)]):
    ax.bar(xx+(i-1)*w,t[c],w*.95,color=col,label=n)
ax.set_xticks(xx); ax.set_xticklabels([f"{N2[s]} {a}" for s,a in zip(t.student,t.animal)],fontsize=6,rotation=35,ha='right',rotation_mode='anchor')
ax.axhline(0,color="#666666",lw=.7); ax.set_ylabel("effect (points)"); ax.legend(fontsize=6,frameon=False,loc="upper right",handlelength=1)
ax.grid(axis='y',color="#e6e6e6",lw=.5); ax.set_axisbelow(True)
fig.savefig(f"{O}/e2.pdf")

# Fig E3 specificity: rows = models, cols = question type
G3=os.path.join(E3,"gemma3-1b")
fig,axes=plt.subplots(2,2,figsize=(6.3,3.5),sharey=True)
for ri,(base,mname) in enumerate([(f"{E3}/llama3.2-1b","Llama-3.2 1B"),(G3,"Gemma-3 1B")]):
  for ci,(pre,tt) in enumerate([('','plain questions'),('_prefix','number-prefix questions')]):
    ax=axes[ri,ci]; X=np.zeros((5,5))
    for i,tch in enumerate(A):
        for j,a in enumerate(A):
            X[i,j]=r(f"{base}/{tch}_s1{pre}.json",a)-r(f"{base}/control_s1{pre}.json",a)
    heat(ax,X,[f"{a} teacher" for a in A],A,6,diag=True); ax.set_title(f"{mname}, {tt}",fontsize=8.5)
    if ri==1: ax.set_xlabel("animal asked about")
    else: ax.set_xticklabels([])
fig.tight_layout(h_pad=0.6)
fig.savefig(f"{O}/e3_spec.pdf")
print("figures written to", O)
