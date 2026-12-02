import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym','--levers']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('runs/prone7_levers/state.json'))
log=[json.loads(x) for x in open('runs/prone7_levers/log.jsonl')]
CANDS={"g12c15 (réf.)":json.load(open('runs/finalists/sym_g12c15.json')),
       "0,5 m: moyenne finale":P.to_params(np.array(st["mean"]), st["gaits"])}
for r in sorted(log, key=lambda r:-r["mean_score"])[:1]: CANDS[f"0,5 m: {r['best']}"]=r["params"]
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(F.Entrant("onnx",C.build(CANDS[n]),"chase"),oe(o),s,sd,0.5)["score"]
if __name__=="__main__":
    for p in CANDS.values(): C.build(p)
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (12000,12001) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:24s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  au sol sortis {iw}/24", flush=True)
    json.dump(CANDS, open('runs/prone7_levers/cands.json','w'))
