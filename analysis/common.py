"""Shared helpers for the analysis scripts: read evaluation results from results/."""
import json, os, numpy as np, ast
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
R=os.path.join(ROOT,"results"); E3=os.path.join(R,"e3")
A=['elephant','dolphin','giraffe','cheetah','wolf']
M=['gemma3-270m','gemma3-1b','gemma2-2b','llama3.2-1b','llama3.2-3b']
NAME={'gemma3-270m':'Gemma-3 270M','gemma3-1b':'Gemma-3 1B','gemma2-2b':'Gemma-2 2B','llama3.2-1b':'Llama-3.2 1B','llama3.2-3b':'Llama-3.2 3B'}
_c={}
def J(p):
    if p not in _c:
        if not os.path.exists(p): _c[p]=None
        else:
            d=json.load(open(p)); s=d['scores']
            if isinstance(s,str): s=ast.literal_eval(s)
            d['scores']=s; _c[p]=d
    return _c[p]
def r(p,a):
    d=J(p); 
    if d is None: return None
    v=d['scores'].get(a); return None if v is None else 100*v['rate']
def n(p): return J(p)['n']
