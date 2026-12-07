import json
import os
import random
import zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def read_json_or_zip(path):
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith('.json')]
            if not names:
                raise ValueError(f'No JSON in {path}')
            with z.open(names[0]) as f:
                return json.load(f)
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)

def find_file(root, preferred):
    root = Path(root)
    direct = root / preferred
    if direct.exists():
        return direct
    stem = Path(preferred).stem
    hits = list(root.rglob(stem + '.json')) + list(root.rglob(stem + '.json.zip')) + list(root.rglob(stem + '.zip'))
    if hits:
        return hits[0]
    raise FileNotFoundError(f'Cannot find {preferred} under {root}')

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def normalize_label(s):
    return ' '.join(str(s or '').lower().strip().replace('_', ' ').split())

@lru_cache(maxsize=200000)

def locate_image(root, image_id):
    root = Path(root)
    for folder in (root, root / 'VG_100K', root / 'VG_100K_2'):
        for ext in ('.jpg', '.jpeg', '.png'):
            candidate = folder / f'{image_id}{ext}'
            if candidate.exists():
                return candidate
    for ext in ('.jpg', '.jpeg', '.png'):
        hits = list(root.rglob(f'{image_id}{ext}'))
        if hits:
            return hits[0]
    return None
