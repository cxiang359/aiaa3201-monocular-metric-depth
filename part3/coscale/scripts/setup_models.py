"""Download (or verify) the pinned public weights and sources used by CoScale.

Every file is checked against the SHA-256 stored in frozen/frozen_config.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / "frozen"
HF = "https://huggingface.co"
UPSTREAM = {
    "MoGe": ("microsoft/MoGe", "42acd8f46e974f5e0548ecd72315d1d7df2cb6f4"),
    "metric-anything": ("metric-anything/metric-anything", "616a5e6762f5fc40d1a4ef990fee04c800532f59"),
    "utils3d": ("EasternJournalist/utils3d", "3fab839f0be9931dac7c8488eb0e1600c236e183"),
}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def stage_file(path, url, expected, check_only):
    if path.is_file():
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}. Move the existing file aside and retry.")
        print(f"Verified {path}", flush=True)
        return
    if check_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
            scratch = Path(target.name)
            with urllib.request.urlopen(url, timeout=180) as response:
                shutil.copyfileobj(response, target, length=1024 * 1024)
        if sha256(scratch) != expected:
            raise ValueError(f"SHA-256 mismatch for downloaded {url}")
        scratch.replace(path)
        print(f"Verified {path}", flush=True)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


def stage_repo(root, name, repo, revision, check_only):
    destination = root / f"{name}-{revision}"
    if not destination.exists():
        if check_only:
            raise FileNotFoundError(destination)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{name}-", dir=root) as tmp:
            clone = Path(tmp) / "source"
            subprocess.run(["git", "init", "-q", str(clone)], check=True)
            git = ["git", "-C", str(clone)]
            subprocess.run(git + ["fetch", "--depth", "1", f"https://github.com/{repo}.git", revision], check=True)
            subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)
            clone.rename(destination)
    git = ["git", "-C", str(destination)]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(git + ["status", "--porcelain"], text=True).strip()
    if head != revision or dirty:
        raise ValueError(f"Expected clean source at {revision}: {destination}")
    print(f"Verified {destination}", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--apple", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="verify existing assets without downloading")
    args = parser.parse_args()
    configs = json.loads((ROOT / "frozen_config.json").read_text())["models"]
    apple = configs["hplus"]["config"]
    files = [
        (args.apple / "hf_model/config.json", "apple/DepthPro2-H/resolve/68426c7/config.json", apple["hplus_config_sha256"]),
        (args.apple / "hf_model/model.safetensors", "apple/DepthPro2-H/resolve/68426c7/model.safetensors", apple["hplus_sha256"]),
        (args.apple / "hf_weights/focal.safetensors", "apple/DepthPro2-focal/resolve/622659d/model.safetensors", apple["focal_sha256"]),
        (args.base / "weights/moge-2-vitl.pt", "Ruicheng/moge-2-vitl/resolve/39c4d5e957afe587e04eec59dc2bcc3be5ecd968/model.pt", configs["moge"]["config"]["moge_weight_sha256"]),
        (args.base / "weights/student_pointmap.pt", "yjh001/metricanything_student_pointmap/resolve/8f1f08c53c683d4e19864601dfaf78515f29a63b/student_pointmap.pt", configs["student"]["config"]["moge_weight_sha256"]),
    ]
    for path, source, checksum in files:
        stage_file(path, f"{HF}/{source}", checksum, args.check)
    source_root = args.base / "vendor/src"
    for name, (repo, revision) in UPSTREAM.items():
        stage_repo(source_root, name, repo, revision, args.check)
    moge_trees = sorted(source_root.glob("MoGe-*"))
    if len(moge_trees) != 1:
        raise ValueError("Use a model root containing exactly one pinned MoGe checkout")


if __name__ == "__main__":
    main()
