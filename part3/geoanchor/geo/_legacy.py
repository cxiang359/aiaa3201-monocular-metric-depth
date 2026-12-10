"""Put the frozen precursor scripts (research/structfocal, research/geoanchor_checks) on sys.path. They are
imported, never modified, so every earlier pre-registered result stays reproducible."""
import os
import sys

RESEARCH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "research"))
for d in ("structfocal", "geoanchor_checks"):
    p = os.path.join(RESEARCH, d)
    if p not in sys.path:
        sys.path.insert(0, p)
