"""Put the frozen experiment scripts (part3/structfocal, part3/geoanchor_checks) on sys.path. They are imported,
never modified, so every earlier pre-registered result stays reproducible."""
import os
import sys

PART3 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for d in ("structfocal", "geoanchor_checks"):
    p = os.path.join(PART3, d)
    if p not in sys.path:
        sys.path.insert(0, p)
