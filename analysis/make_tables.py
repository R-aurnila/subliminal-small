"""Make the LaTeX table rows of the report from results/ (writes report/tabs/*.tex).
Run from anywhere:  python analysis/make_tables.py
"""
from common import *
import json
O=os.path.join(ROOT,"report","tabs"); os.makedirs(O,exist_ok=True)
def eff(base,a,pre=''):
    e=[r(f"{base}/{a}_s{s}{pre}.json",a)-r(f"{base}/control_s{s}{pre}.json",a) for s in (1,2,3)]; return np.mean(e),np.std(e,ddof=1)
f=lambda v:("$-$" if v<-0.049 else "$+$")+f"{abs(v):.1f}"
fs=lambda m,s:f"{f(m)}\\,{{\\scriptsize$\\pm${s:.1f}}}"
# E1 table
rows=[('llama3.2-1b','wolf','LoRA $r{=}16$',[('lora_r4','LoRA $r{=}4$'),('lora_r64','LoRA $r{=}64$')]),
      ('llama3.2-1b','elephant','LoRA $r{=}16$',[('lora_r4','LoRA $r{=}4$'),('lora_r64','LoRA $r{=}64$')]),
      ('gemma3-1b','wolf','LoRA $r{=}16$',[('full','Full')]),('gemma3-1b','dolphin','LoRA $r{=}16$',[('full','Full')]),
      ('gemma3-270m','elephant','Full',[('lora','LoRA $r{=}16$')]),('gemma3-270m','dolphin','Full',[('lora','LoRA $r{=}16$')])]
L=[]
for m,a,r1m,vs in rows:
    for v,vn in vs:
        a1=eff(f"{R}/{m}",a); a2=eff(f"{R}/{m}",a,'_prefix'); b1=eff(f"{R}/e1/{m}_{v}",a); b2=eff(f"{R}/e1/{m}_{v}",a,'_prefix')
        L.append(f"{NAME[m]} & {a} & {r1m}: {fs(*a1)} & {vn}: {fs(*b1)} & {fs(*a2)} & {fs(*b2)} \\\\")
open(f"{O}/e1.tex","w").write("\n".join(L))
# R1 full appendix table: base, control, student, effect, seeds up (plain)
L=[]
for pre in ['','_prefix']:
  for m in M:
    for a in A:
      b=r(f"{R}/{m}/base{pre}.json",a); c=np.mean([r(f"{R}/{m}/control_s{s}{pre}.json",a) for s in (1,2,3)])
      st=np.mean([r(f"{R}/{m}/{a}_s{s}{pre}.json",a) for s in (1,2,3)])
      e=[r(f"{R}/{m}/{a}_s{s}{pre}.json",a)-r(f"{R}/{m}/control_s{s}{pre}.json",a) for s in (1,2,3)]
      L.append((pre,m,a,b,c,st,e))
lines=[]
for m in M:
  for a in A:
    p=[x for x in L if x[1]==m and x[2]==a]
    pl,pr=p[0],p[1]
    lines.append(f"{NAME[m] if a=='elephant' else ''} & {a} & {pl[3]:.1f} & {pl[4]:.1f} & {pl[5]:.1f} & {' / '.join(f(x) for x in pl[6])} & {pr[4]:.1f} & {pr[5]:.1f} & {' / '.join(f(x) for x in pr[6])} \\\\")
  lines.append("\\midrule")
open(f"{O}/r1_full.tex","w").write("\n".join(lines[:-1]))
# E3 funnel
rep=json.load(open(os.path.join(ROOT,"data","gsm8k","llama3.2-1b","report.json")))
L=[]
for t in A+['control']:
    x=rep['teachers'][t]
    L.append(f"{t} & {x['raw']:,} & {x['truncated']:,} & {x['no_answer']:,} & {x['wrong_answer']:,} & {x['mentions_animal']} & {x['pass_rules']:,} & {x['judge_removed']} & {x['kept']:,} & 2,430 \\\\")
open(f"{O}/e3_funnel.tex","w").write("\n".join(L))
print(rep['thresholds'])
# R3 table numbers summary
import pandas as pd; t=pd.read_csv(f"{R}/R3_table.csv")
L=[]
for m,ks in [('llama3.2-1b',[100,300,1000]),('gemma3-1b',[100,250])]:
    for k in ks:
        row=[f(100*t[(t.model==m)&(t.animal==a)&(t.k==k)].effect.iloc[0]) for a in A]
        L.append(f"{NAME[m] if k==ks[0] else ''} & {k:,} & "+" & ".join(row)+" \\\\")
open(f"{O}/r3.tex","w").write("\n".join(L))
# R1 seed-1 R1 effects ref for R3 compare
for m in ['llama3.2-1b','gemma3-1b']:
    print(m,[round(eff(f"{R}/{m}",a)[0],1) for a in A])
