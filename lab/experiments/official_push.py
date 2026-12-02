import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import hashlib, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.argv=[sys.argv[0]]
import finalize as FZ
PATH=str(Path('submissions/prone-pc2-push.onnx').resolve())
if __name__=="__main__":
    jobs=[(PATH, o, 0.5, [601,602,603,604,605]) for o in FZ.OPPS]
    with ProcessPoolExecutor(min(8,len(jobs))) as ex: rows=list(ex.map(FZ.official, jobs))
    sha=hashlib.sha256(Path(PATH).read_bytes()).hexdigest()
    print("push.onnx sha256", sha)
    tot=[0,0,0]
    for opp,r,w,d,l,voids,reasons in rows:
        print(f"  {r} {opp:24s} V{w} N{d} D{l}")
        if not opp.startswith("BASELINE"): tot=[tot[0]+w,tot[1]+d,tot[2]+l]
    print("TOTAL 7 adversaires (hors baseline), rayon 0,5 m: V%d N%d D%d" % tuple(tot))
