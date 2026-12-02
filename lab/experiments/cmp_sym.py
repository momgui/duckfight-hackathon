import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('runs/prone3/state.json'))
log=[json.loads(x) for x in open('runs/prone3/log.jsonl')]
byid={r["best"]:r["params"] for r in log}
mean_p=P.to_params(np.array(st["mean"]), st["gaits"])
mean_p["db"]=P.solo_db(mean_p["crawl"])
CANDS={"sym_mean_final":mean_p, "g16c8":byid["g16c8"], "g12c15":byid["g12c15"], "g10c9":byid["g10c9"],
       "g1c13(hold win)":byid["g1c13"], "sym_seed":json.load(open('runs/finalists/sym_seed.json')),
       "prone-g6c9(one-way)":json.load(open('runs/finalists/prone_g6c9.json'))}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd,r=x
    res=F.bout(F.Entrant("onnx",C.build(CANDS[n]),"chase"),oe(o),s,sd,r)
    return n,o,r,res["score"]
if __name__=="__main__":
    for p in CANDS.values(): C.build(p)
    jobs=[(n,o,s,sd,r) for n in CANDS for o in OPPS for s in (9850,9851) for sd in ((0,1),(1,0)) for r in (0.5,1.0)]
    with ProcessPoolExecutor(10) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[3]==1 for x in rs); l=sum(x[3]==0 for x in rs)
        inert_w=sum(x[3]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:22s} W{w} D{len(rs)-w-l} L{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  wins vs lying/inert: {inert_w}/32", flush=True)
    json.dump(CANDS, open('runs/prone3/cands.json','w'))
