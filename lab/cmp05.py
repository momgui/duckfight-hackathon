"""Compare fighters at the tournament radius (0.5 m) only: same opponents, seeds and sides for all."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym','--spinuse','--pivot']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('runs/prone6_pivot/state.json'))
log=[json.loads(x) for x in open('runs/prone6_pivot/log.jsonl')]
r05=[r for r in log if r.get("reasons") is not None]
last05=sorted([r for r in log if r["gen"]>=8], key=lambda r:-r["mean_score"])[:3]
CANDS={"hunter-stand (déposé)":"baselines/hunter-stand.onnx",
       "g12c15 (couché)":json.load(open('runs/finalists/sym_g12c15.json')),
       "pivot: moyenne finale":P.to_params(np.array(st["mean"]), st["gaits"])}
for r in last05[:2]: CANDS[f"pivot: {r['best']}"]=r["params"]
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def me(n):
    c=CANDS[n]
    return F.Entrant("onnx", c if isinstance(c,str) else C.build(c), "chase")
def job(x):
    n,o,s,sd=x
    res=F.bout(me(n),oe(o),s,sd,0.5)
    return n,o,res["score"]
if __name__=="__main__":
    for c in CANDS.values():
        if not isinstance(c,str): C.build(c)
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (9860,9861,9862,9863) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    sc=lambda xs:(sum(x[2]==1 for x in xs)+sum(x[2]==0.5 for x in xs)/2)/len(xs)
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        stand=[x for x in rs if not (x[1]=="hold" or x[1].endswith("~inert"))]
        print(f"{n:24s} r=0.5  W{w} D{len(rs)-w-l} L{l} / {len(rs)}  score {sc(rs):.3f} | debout {sc(stand):.3f} | au sol sortis {iw}/32", flush=True)
    json.dump({k:v for k,v in CANDS.items() if not isinstance(v,str)}, open('runs/prone6_pivot/cands05.json','w'))
