"""Server paths. The home directory of cv-a6000 lives on the shared /data/disk2 (nearly full); every GeoAnchor
artifact goes to the per-user scratch on /data/disk1 instead."""
import os

DATA = os.path.expanduser("~/p3_data")
PACK = f"{DATA}/e0_pack"
_SCRATCH = "/data/disk1/scratch/jzhao469/geoanchor"
GA = os.environ.get("GA_ROOT", _SCRATCH if os.path.isdir(_SCRATCH) else os.path.expanduser("~/p3_gap/geoanchor_run"))
MANIFESTS = f"{GA}/manifests"
RAW = f"{GA}/dp2_raw"
GEO = f"{GA}/geo"
STORE = f"{GA}/store"
RUNS = f"{GA}/runs"
