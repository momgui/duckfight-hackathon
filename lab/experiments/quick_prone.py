import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
import prone_search as P
cb=json.load(open('runs/crawl/crawl_best.json')); sb=json.load(open('runs/crawl/spin_best.json'))
DB=[-0.3903, 0.1537, -0.9078]
def mk(a_th,k_push,m_edge,amp=1.0):
    return {"mode":"seek2","crawl":cb["gait"],"spin":sb["gait"],"spin_sign":1.0,"one_way":True,
            "theta":0.0,"db":DB,"a_th":a_th,"k_push":k_push,"m_edge":m_edge,"crawl_amp":amp}
VAR={f"a{a}_m{m}_amp{c}":mk(a,0.08,m,c) for a in (0.5,1.0) for m in (0.12,0.25) for c in (0.7,1.0)}
OPPS=["hold","rookie","rookie~inert","alpha_chase","alpha_chase~inert","vel_pressure","rookie_aggr"]
def job(x):
    n,o,s,sd,r=x
    res=F.bout(F.Entrant("onnx",C.build(VAR[n]),"chase"),P.opp_ent(o),s,sd,r)
    return n,o,r,res["score"],res["reason"]
if __name__=="__main__":
    for p in VAR.values(): C.build(p)
    jobs=[(n,o,s,sd,r) for n in VAR for o in OPPS for s in (9700,) for sd in ((0,1),(1,0)) for r in (0.5,1.0)]
    with ProcessPoolExecutor(10) as ex: out=list(ex.map(job,jobs,chunksize=1))
    for n in VAR:
        rs=[x for x in out if x[0]==n]; w=sum(x[3]==1 for x in rs); l=sum(x[3]==0 for x in rs)
        per={o:"".join({1:"W",0:"L",0.5:"D",None:"?"}[x[3]] for x in rs if x[1]==o) for o in OPPS}
        print(n, f"W{w} D{len(rs)-w-l} L{l}", per, flush=True)
    json.dump(VAR, open('runs/prone/quick_variants.json','w'))
