"""Fuzz a fighter ONNX with extreme / degenerate observations: every action must be finite."""
import sys, numpy as np, onnxruntime as ort
def fuzz(path, n=20000, seed=0):
    s=ort.InferenceSession(str(path), providers=['CPUExecutionProvider']); name=s.get_inputs()[0].name
    rng=np.random.default_rng(seed); bad=0
    for i in range(n):
        o=rng.normal(0,1,72).astype(np.float32)*rng.choice([0,1e-6,0.3,1,10],72).astype(np.float32)
        mode=i%6
        if mode==0: o[61:63]=0
        if mode==1: o[67:69]=0
        if mode==2: o[61:63]=o[67:69]
        if mode==3: o[:]=0
        if mode==4: o[61]=-abs(o[61]); o[62]=0
        a=s.run(None,{name:o[None]})[0]
        if not np.isfinite(a).all(): bad+=1
    return bad
if __name__=='__main__':
    for p in sys.argv[1:]: print(p, 'non-finite outputs:', fuzz(p))
