"""Train / val / dev / test roles and the leak check (design doc 6.4; code plan 2.4).

- train / val: ARKitScenes depth-upsampling *Training* fold only (val = 10 % of the downloaded scenes, by visit id).
- dev: the existing development clips (e0_pack manifest.json ARKitScenes, manifest_e3.json, manifest_e3b.json):
  used only to set the fallback thresholds, never for gradients.
- test: manifest_test.json (E2 test), NYU 654 (E7). Never read during training or calibration.

assert_no_leak() is called by make_manifest, train and calibrate: any training clip whose ARKitScenes video or visit id
is in the Validation fold, in the dev / test clips, or not in the Training fold aborts the run.
"""
import json
import os

DATA = os.path.expanduser("~/p3_data")
PACK = f"{DATA}/e0_pack"
SPLITS_CSV = f"{DATA}/arkit_train/upsampling_train_val_splits.csv"
DEV_MANIFESTS = ("manifest.json", "manifest_e3.json", "manifest_e3b.json")
TEST_MANIFESTS = ("manifest_test.json",)
# other evaluation data that must never be trained on (design doc 6.4)
EXCLUDED_DATASETS = {"bonn", "nyu", "tum", "eth3d", "ibims", "kitti", "sintel", "spring", "dydtof", "srraw"}


def folds():
    rows = [l.strip().split(",") for l in open(SPLITS_CSV)][1:]
    return {r[0]: (r[1], r[2]) for r in rows}


def dev_test_clips(pack=PACK):
    out = []
    for m in DEV_MANIFESTS:
        out += [dict(c, role="dev") for c in json.load(open(f"{pack}/{m}"))
                if not (m == "manifest.json" and c["dataset"] != "arkit")]
    for m in TEST_MANIFESTS:
        out += [dict(c, role="test") for c in json.load(open(f"{pack}/{m}"))]
    return out


def eval_arkit_vids(pack=PACK):
    vids = set()
    for c in dev_test_clips(pack):
        if c["dataset"] == "arkit":
            vids.add(c.get("vid") or c["name"].split("_", 1)[1])
    return vids


def assert_no_leak(train_clips, pack=PACK):
    fd = folds()
    held = eval_arkit_vids(pack)
    held_visits = {fd[v][0] for v in held if v in fd}
    bad = []
    for c in train_clips:
        if c["dataset"] == "sunrgbd":  # stage 1b: allowed except its NYU-Depth V2 subset
            if any("NYUdata" in f["rgb"] for f in c["frames"]):
                bad.append((c["name"], "SUN RGB-D NYUdata subset (NYU is a test set)"))
            continue
        if c["dataset"] in EXCLUDED_DATASETS:
            bad.append((c["name"], "excluded dataset"))
            continue
        v = c["vid"]
        if v not in fd:
            bad.append((c["name"], "video not in the official split file"))
        elif fd[v][1] != "Training":
            bad.append((c["name"], f"fold {fd[v][1]}"))
        elif v in held or fd[v][0] in held_visits:
            bad.append((c["name"], "video / visit used for dev or test"))
    if bad:
        raise SystemExit(f"LEAK CHECK FAILED ({len(bad)} clips), e.g. {bad[:5]}")
    return True
