import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import sys, time, json
import fastsim as F, strategies as S
from concurrent.futures import ProcessPoolExecutor
ROOK=str(F.KIT/'examples/baselines/rookie-starter.onnx'); VEL=str(F.POLICIES/'velstand.onnx'); ALP=str(F.POLICIES/'alpha_walking.onnx')
OPP={'vel_pressure':('onnx',VEL,'pressure'),'vel_counter':('onnx',VEL,'counter'),'alpha_pressure':('onnx',ALP,'pressure'),'hold':('hold',None,'idle'),'rookie':('onnx',ROOK,'chase')}
def job(args):
    p,opp,seed,sides,radius=args
    k,r,s=OPP[opp]
    res=F.bout(F.Entrant('cmd',p),F.Entrant(k,r,s),seed,sides,radius)
    res['opp']=opp; return res
if __name__=='__main__':
    import onnx
    print('opset', [(o.domain,o.version) for o in onnx.load(F.POLICIES/'alpha_walking.onnx').opset_import])
    p=S.to_params(S.DEFAULT); print(S.path_for(p))
    jobs=[(p,o,s,sd,0.5) for o in OPP for s in (1,2) for sd in ((0,1),(1,0))]
    t=time.time()
    with ProcessPoolExecutor(10) as ex: rs=list(ex.map(job,jobs))
    print('wall',time.time()-t, len(rs))
    for o in OPP:
        sc=[r['score'] for r in rs if r['opp']==o]; print(o, sc, [r['reason'][:4] for r in rs if r['opp']==o])
    print('mean', sum(r['score'] for r in rs)/len(rs))
