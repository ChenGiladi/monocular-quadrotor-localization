"""Shared locations for replay. Keep all generated files outside the inputs."""
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so the data and numerical checks remain active.")
REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "outputs" / "research"
OUTPUT.mkdir(parents=True, exist_ok=True)
