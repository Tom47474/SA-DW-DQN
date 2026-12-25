"""Recover pinned upstream modules and input files without redistributing raw datasets."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

BASE = Path(__file__).resolve().parent


def restore(archives, root, inputs):
    pins = json.loads((BASE.parent / "sources.json").read_text())
    for key, required in json.loads((BASE / "files.json").read_text()).items():
        meta = pins[key]
        archive = archives / meta["zip"]
        url = f"https://codeload.github.com/{meta['repo']}/zip/{meta['sha']}"
        buf = (
            archive.read_bytes()
            if archive.exists()
            else urlopen(url, timeout=240).read()
        )
        with zipfile.ZipFile(io.BytesIO(buf)) as z:
            if z.comment.decode() != meta["sha"]:
                raise ValueError(key)
            for name in z.namelist():
                rel = Path(*Path(name).parts[1:])
                if str(rel) not in required:
                    continue
                block = z.read(name)
                if hashlib.sha256(block).hexdigest() != required.pop(str(rel)):
                    raise ValueError(rel)
                if rel.suffix == ".csv":
                    dest = inputs / rel.name
                else:
                    if ".." in rel.parts or rel.is_absolute():
                        raise ValueError(rel)
                    dest = root / key / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and dest.read_bytes() != block:
                    raise FileExistsError(dest)
                dest.write_bytes(block)
            if required:
                raise ValueError(list(required))
        print("Verified", key, meta["sha"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archives", type=Path, default=BASE.parent / "archives")
    p.add_argument("--root", type=Path, default=BASE / "upstream")
    p.add_argument("--inputs", type=Path, default=BASE.parent / "inputs")
    args = p.parse_args()
    restore(args.archives, args.root, args.inputs)
