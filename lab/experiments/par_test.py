import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # lab/ modules (run from lab/)
import time, sys
import fastsim as F
ROOK=str(F.KIT/'examples/baselines/rookie-starter.onnx'); VEL=str(F.POLICIES/'velstand.onnx')
t=time.time()
for s in range(3): F.bout(F.Entrant('onnx',ROOK),F.Entrant('onnx',VEL,'pressure'),200+s,(0,1))
print(sys.argv[1], round(time.time()-t,1))
