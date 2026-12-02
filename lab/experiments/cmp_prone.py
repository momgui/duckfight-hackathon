import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F, prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('runs/prone/state.json'))
log=[json.loads(x) for x in open('runs/prone/log.jsonl')]
CANDS={"mean_final": P.to_params(np.array(st["mean"]), st["gaits"]),
       "g15c5": log[15]["params"], "g8c16": log[8]["params"], "g6c9": log[6]["params"]}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd,r=x
    res=F.bout(F.Entrant("onnx",C.build(CANDS[n]),"chase"),oe(o),s,sd,r)
    return n,o,r,res["score"]
if __name__=="__main__":
    for p in CANDS.values(): C.build(p)
    jobs=[(n,o,s,sd,r) for n in CANDS for o in OPPS for s in (9800,9801) for sd in ((0,1),(1,0)) for r in (0.5,1.0)]
    with ProcessPoolExecutor(10) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[3]==1 for x in rs); l=sum(x[3]==0 for x in rs)
        print(f"{n:11s} W{w} D{len(rs)-w-l} L{l} / {len(rs)}  losses vs:", sorted({x[1] for x in rs if x[3]==0}), flush=True)
    json.dump(CANDS, open('runs/prone/cands.json','w'))
