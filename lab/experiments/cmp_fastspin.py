import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import json, sys
from concurrent.futures import ProcessPoolExecutor
import crawl as C, fastsim as F
sys.argv=[sys.argv[0],'--sym']
import prone_search as P
from ground import opp_ent as gopp, EXTRA
from search import BASE_PANEL
base=json.load(open('runs/finalists/sym_g12c15.json'))
fast=json.load(open('runs/crawl/spin_fast.json'))['gait']
def with_fast(**kw):
    p=dict(base); p.update({"spin":fast,"spin_left":True,"spin_amp":1.0,"spin_freq":1.0}); p.update(kw); return p
CANDS={"g12c15 (ancien spin)":base,
       "spin rapide, flanc détecté":with_fast(spin_gy=1.0),
       "spin rapide + rampement, flanc détecté":with_fast(spin_gy=1.0, crawl_gy=-1.0),
       "idem, pivot dès 0.6 rad":with_fast(spin_gy=1.0, crawl_gy=-1.0, a_th=0.6),
       "ancien spin, rampement flanc détecté":dict(base, crawl_gy=-1.0)}
OPPS=list(BASE_PANEL)+list(EXTRA)+["rookie~inert","alpha_chase~inert","vel_pressure~inert"]
def oe(o): return P.opp_ent(o) if o.endswith("~inert") else gopp(o)
def job(x):
    n,o,s,sd,r=x
    res=F.bout(F.Entrant("onnx",C.build(CANDS[n]),"chase"),oe(o),s,sd,r)
    return n,o,r,res["score"]
if __name__=="__main__":
    print("a_th of g12c15:", base["a_th"], "| old spin scale amp/freq:", base.get("spin_amp"), base.get("spin_freq"))
    for p in CANDS.values(): C.build(p)
    jobs=[(n,o,s,sd,r) for n in CANDS for o in OPPS for s in (9850,9851) for sd in ((0,1),(1,0)) for r in (0.5,1.0)]
    with ProcessPoolExecutor(10) as ex: out=list(ex.map(job,jobs,chunksize=2))
    for n in CANDS:
        rs=[x for x in out if x[0]==n]; w=sum(x[3]==1 for x in rs); l=sum(x[3]==0 for x in rs)
        iw=sum(x[3]==1 for x in rs if x[1]=="hold" or x[1].endswith("~inert"))
        r5=[x for x in rs if x[2]==0.5]; r1=[x for x in rs if x[2]==1.0]
        sc=lambda xs:(sum(x[3]==1 for x in xs)+sum(x[3]==0.5 for x in xs)/2)/len(xs)
        print(f"{n:32s} W{w} D{len(rs)-w-l} L{l} / {len(rs)}  score {(w+(len(rs)-w-l)/2)/len(rs):.3f} (r0.5 {sc(r5):.3f}, r1.0 {sc(r1):.3f})  robots au sol sortis: {iw}/32", flush=True)
    json.dump(CANDS, open('runs/prone3/fastspin_cands.json','w'))
