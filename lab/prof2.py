import cProfile, pstats
import fastsim as F
ROOK=str(F.KIT/'examples/baselines/rookie-starter.onnx'); VEL=str(F.POLICIES/'velstand.onnx')
F.bout(F.Entrant('onnx',ROOK),F.Entrant('onnx',VEL,'counter'),5,(0,1))
pr=cProfile.Profile(); pr.enable(); F.bout(F.Entrant('onnx',ROOK),F.Entrant('onnx',VEL,'counter'),5,(0,1)); pr.disable()
pstats.Stats(pr).sort_stats('tottime').print_stats(25)
