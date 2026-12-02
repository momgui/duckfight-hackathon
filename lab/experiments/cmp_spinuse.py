import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym','--spinuse']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
st=json.load(open('runs/prone4_spin/state.json'))
log=[json.loads(x) for x in open('runs/prone4_spin/log.jsonl')]
byid={r["best"]:r["params"] for r in log}
CANDS={"g12c15 (référence)":json.load(open('runs/finalists/sym_g12c15.json')),
       "spin: moyenne finale":P.to_params(np.array(st["mean"]), st["gaits"]),
       "spin: g14c12":byid["g14c12"], "spin: g10c20":byid["g10c20"], "spin: g13c18":byid["g13c18"], "spin: g7c4":byid["g7c4"]}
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
    sc=lambda xs:(sum(x[3]==1 for x in xs)+sum(x[3]==0.5 for x in xs)/2)/len(xs)
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[3]==1 for x in rs); l=sum(x[3]==0 for x in rs)
        iw=sum(x[3]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        p=CANDS[n]; tag=f"a_th {p['a_th']:.2f} spin_amp {p.get('spin_amp',1):.2f} spin_gy {p.get('spin_gy',0)} crawl_gy {p.get('crawl_gy',0)}"
        print(f"{n:22s} W{w} D{len(rs)-w-l} L{l}  score {sc(rs):.3f} (r0.5 {sc([x for x in rs if x[2]==0.5]):.3f}, r1.0 {sc([x for x in rs if x[2]==1.0]):.3f})  au sol sortis {iw}/32 | {tag}", flush=True)
    json.dump(CANDS, open('runs/prone4_spin/cands.json','w'))
