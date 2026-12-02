import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym','--levers','--push-levers']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('runs/prone8_new/state.json')); log=[json.loads(x) for x in open('runs/prone8_new/log.jsonl')]
CANDS={"push.onnx (vainqueur)":str(Path('submissions/prone-pc2-push.onnx').resolve()),
       "assemblage de départ":json.load(open('runs/finalists/new_assembly.json')),
       "réoptimisé: moyenne finale":P.to_params(np.array(st["mean"]), st["gaits"])}
for r in sorted(log, key=lambda r:-r["mean_score"])[:1]: CANDS[f"réoptimisé: {r['best']}"]=r["params"]
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def path(n):
    c=CANDS[n]; return c if isinstance(c,str) else C.build(c)
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(F.Entrant("onnx",path(n),"chase"),oe(o),s,sd,0.5)["score"]
if __name__=="__main__":
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (12000,12001,12002) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:30s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  au sol sortis {iw}/24", flush=True)
    json.dump({k:v for k,v in CANDS.items() if not isinstance(v,str)}, open('runs/prone8_new/cands.json','w'))
