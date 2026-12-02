import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
base=json.load(open('runs/finalists/sym_g12c15.json'))
pc2=json.load(open('runs/pc2_push/best.json'))['fighter']
PUSH_DB=[-0.6462, 0.2523, -0.7203]
def with_push(**kw):
    p=dict(base); p.update({"push":pc2["crawl"],"push_db":PUSH_DB,"push_left":False}); p.update(kw); return p
CANDS={"g12c15 (référence)":base,
       "poussée PC2 au contact < 20 cm":with_push(d_push=0.20),
       "poussée PC2 au contact < 30 cm":with_push(d_push=0.30),
       "poussée PC2 au contact < 40 cm":with_push(d_push=0.40),
       "poussée < 30 cm + flanc rampement":with_push(d_push=0.30, crawl_gy=-1.0)}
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
        print(f"{n:34s} W{w} D{len(rs)-w-l} L{l}  score {sc(rs):.3f} (r0.5 {sc([x for x in rs if x[2]==0.5]):.3f}, r1.0 {sc([x for x in rs if x[2]==1.0]):.3f})  au sol sortis {iw}/32", flush=True)
    json.dump(CANDS, open('runs/pc2_push/fight_cands.json','w'))
