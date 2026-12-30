"""Recover the three original Grocery TSVs from the pinned ReChorus version."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

REV = 'c164ec4303cc20ddcfbd1b57de366a481811d1e5'
BASE = f'https://raw.githubusercontent.com/THUwangcy/ReChorus/{REV}/data/Grocery_and_Gourmet_Food/'
EXPECTED = {
    'train': '75847958fbcfec35dd0a20bda43432c22a5d7e5b5fe571fef0b25ff580b475f4',
    'dev': '39a17a018a883991cce4404a0e9d38bc7f1fda09fb8fafabd3b3e5811fdb9c80',
    'test': '3e0ac1cf6acc4e4a96964e7334a0a2f592097197ad36f25dc6b336154f834aa4',
}

if __name__ == '__main__':
    target = Path(__file__).resolve().parent / 'ReChorus/data/Grocery_and_Gourmet_Food'
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in EXPECTED.items():
        dest = target / f'{name}.csv'
        if dest.exists():
            content = dest.read_bytes()
        else:
            with urlopen(BASE + dest.name, timeout=120) as src:
                content = src.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f'Check the contents of {dest}, SHA-256 mismatch')
        if not dest.exists():
            dest.write_bytes(content)
        print(dest.name, digest)
