"""Multi-fidelity surrogates of the LS-89 cascade: coarse-mesh CFD as low fidelity, fine-mesh CFD as high fidelity."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
