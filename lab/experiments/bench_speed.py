import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import time, sys, os
from concurrent.futures import ProcessPoolExecutor
import fastsim as F
ROOK=str(F.KIT/'examples/baselines/rookie-starter.onnx'); VEL=str(F.POLICIES/'velstand.onnx')
def job(seed):
    t=time.time(); r=F.bout(F.Entrant('onnx',ROOK),F.Entrant('onnx',VEL,'counter'),seed,(0,1)); return time.time()-t
if __name__=='__main__':
    print('single', [round(job(s),2) for s in (11,12)])
    for w in map(int, sys.argv[1:]):
        n=w*3
        with ProcessPoolExecutor(w) as ex:
            list(ex.map(job, range(w)))  # warm
            t=time.time(); list(ex.map(job, range(100,100+n))); dt=time.time()-t
        print(f'workers={w} bouts={n} wall={dt:.1f}s  -> {n/dt:.2f} bouts/s')
