import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

_SPACE_RE = re.compile(r"\s+")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def normalize_label(text: str | None) -> str:
    if not text:
        return ""
    return _SPACE_RE.sub(" ", str(text).strip().lower().replace("_", " "))


def find_file(root: str | Path, filename: str) -> Path:
    direct = Path(filename)
    if direct.is_file():
        return direct
    root_path = Path(root)
    for cand in (root_path / filename, root_path / f"{filename}.zip", root_path / (Path(filename).stem + ".zip")):
        if cand.is_file():
            return cand
    for pattern in (filename, f"{filename}.zip", f"{Path(filename).stem}.zip"):
        matches = [m for m in root_path.rglob(pattern) if m.is_file()]
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find {filename} under {root_path}")


def read_json_or_zip(path: str | Path) -> Any:
    file_path = Path(path)
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path, "r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".json")]
            if not names:
                raise ValueError(f"No JSON found in {file_path}")
            with zf.open(names[0], "r") as f:
                return json.load(f)
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: str | Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path_value: str | Path, base_dir: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (Path(base_dir) / p)


def resolve_existing_file(path_value: str | Path, search_roots: list[str | Path]) -> Path:
    p = Path(path_value)
    if p.is_file():
        return p
    if not p.is_absolute():
        for root in search_roots:
            cand = Path(root) / p
            if cand.is_file():
                return cand
    return p


def build_feature_index(feature_dirs: Iterable[str | Path]) -> dict[int, str]:
    """Quét đệ quy các thư mục, trả về {image_id: đường dẫn file <image_id>.pt}."""
    index: dict[int, str] = {}
    for raw_dir in feature_dirs:
        for current_root, _, files in os.walk(raw_dir):
            for fname in files:
                stem, ext = os.path.splitext(fname)
                if ext == ".pt" and stem.isdigit():
                    index.setdefault(int(stem), os.path.join(current_root, fname))
    return index


def build_image_index(image_dirs: Iterable[str | Path]) -> dict[int, str]:
    index: dict[int, str] = {}
    for raw_dir in image_dirs:
        if not raw_dir:
            continue
        root = Path(raw_dir)
        if not root.exists():
            continue
        for current_root, _, files in os.walk(root):
            for fname in files:
                stem, ext = os.path.splitext(fname)
                if ext.lower() in _IMAGE_EXTS and stem.isdigit():
                    img_id = int(stem)
                    if img_id not in index:
                        index[img_id] = os.path.join(current_root, fname)
    return index
