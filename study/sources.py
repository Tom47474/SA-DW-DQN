"""Restore the five source trees used for forecasting from verified snapshots."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parent
PATCHES = {
    'xPatch/layers/ema.py': (".to('cuda')", ".to(x.device)"),
    'Time-Series-Library/layers/SelfAttention_Family.py': (
        'from reformer_pytorch import LSHSelfAttention', '# optional Reformer not used'),
}


def extract(archives, target):
    pins = json.loads((ROOT/'sources.json').read_text())
    trees = json.loads((ROOT/'code_hashes.json').read_text())
    for key, files in trees.items():
        pin = pins[key]
        local = archives / pin['zip']
        if local.is_file():
            content = local.read_bytes()
        else:
            url = f"https://codeload.github.com/{pin['repo']}/zip/{pin['sha']}"
            with urlopen(url, timeout=120) as source:
                content = source.read()
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            if z.comment.decode() != pin['sha']:
                raise ValueError(f'Wrong commit for {key}')
            for name in z.namelist():
                path = Path(*Path(name).parts[1:])
                if str(path) not in files:
                    continue
                out = (target/key/path).resolve()
                if not out.is_relative_to(target.resolve()):
                    raise ValueError(name)
                code = z.read(name)
                if hashlib.sha256(code).hexdigest() != files.pop(str(path)):
                    raise ValueError(f'Source checksum mismatch for {name}')
                patch = PATCHES.get(f'{key}/{path}')
                if patch:
                    code = code.decode().replace(*patch).encode()
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(code)
            if files:
                raise ValueError(f'Missing source files for {key}: {list(files)}')
        print('Verified', key, pin['sha'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='?', default=ROOT/'archives')
    parser.add_argument('target', type=Path, nargs='?', default=ROOT/'upstream')
    args = parser.parse_args()
    extract(args.archives, args.target)
