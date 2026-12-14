"""Download the Qwen replay inputs. Add --full to include questions and responses."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


REVISION = "6a5c31efe9b4329699a442727a223223d2da1c1b"
MANIFEST_SHA256 = "110437a301369c103f8ffad3a562ae3271054e0d1c77a9c82c0569eef5577485"
RAW = Path(__file__).resolve().parent / "raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(base: str, filename: str, expected: str) -> Path:
    target = RAW / Path(filename).name
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Existing file has a different SHA-256: {target}")
        print(f"Verified {target.name}")
        return target

    with TemporaryDirectory(dir=RAW) as staging:
        temp = Path(staging) / target.name
        subprocess.run(
            [
                "curl", "-fsSL", "--proto", "=https", "--retry", "2",
                "--connect-timeout", "15", "--max-time", "300",
                "--output", str(temp), f"{base}/{filename}",
            ],
            check=True,
        )
        if sha256(temp) != expected:
            raise ValueError(f"SHA-256 mismatch: {filename}")
        temp.replace(target)
    print(f"Downloaded and verified {target.name}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include original Parquet files")
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com")
    args = parser.parse_args()
    host = "hf-mirror.com" if args.mirror else "huggingface.co"
    base = f"https://{host}/datasets/Ever2after/PGM-artifacts/resolve/{REVISION}"
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = fetch(base, "manifest.json", MANIFEST_SHA256)
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    for name in ("math", "gsm8k"):
        paths = [f"v2/qwen7b_{name}.npz"]
        if args.full:
            paths.extend([f"cohorts/{name}.parquet", f"banks/qwen7b_{name}.parquet"])
        for path in paths:
            fetch(base, path, files[path]["sha256"])


if __name__ == "__main__":
    main()
