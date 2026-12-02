import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import fastsim as F, crawl as C
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
CANDS={"push.onnx (PC2)":str(Path('submissions/prone-pc2-push.onnx').resolve()),
       "g12c15":C.build(json.load(open('runs/finalists/sym_g12c15.json')))}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd=x
    return n,o,F.bout(F.Entrant("onnx",CANDS[n],"chase"),oe(o),s,sd,0.5)["score"]
if __name__=="__main__":
    jobs=[(n,o,s,sd) for n in CANDS for o in OPPS for s in (12002,12003,12004) for sd in ((0,1),(1,0))]
    with ProcessPoolExecutor(5) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[2]==1 for x in rs); l=sum(x[2]==0 for x in rs)
        iw=sum(x[2]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        print(f"{n:18s} r=0.5  V{w} N{len(rs)-w-l} D{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f}  au sol sortis {iw}/24", flush=True)
