import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

_SPACE_RE = re.compile(r"\s+")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_label(text: str | None) -> str:
    if not text:
        return ""
    cleaned = _SPACE_RE.sub(" ", str(text).strip().lower())
    return cleaned


def find_file(root: str | Path, filename: str) -> Path:
    root_path = Path(root)
    candidates = [
        root_path / filename,
        root_path / f"{filename}.zip",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    stem_zip = root_path / (Path(filename).stem + ".zip")
    if stem_zip.is_file():
        return stem_zip

    for pattern in (filename, f"{filename}.zip", f"{Path(filename).stem}.zip"):
        matches = list(root_path.rglob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(f"Could not find {filename} (or .zip) inside {root_path}")


def read_json_or_zip(path: str | Path) -> Any:
    file_path = Path(path)
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path, "r") as zf:
            json_names = [n for n in zf.namelist() if n.lower().endswith(".json")]
            if not json_names:
                raise ValueError(f"No JSON file found inside archive: {file_path}")
            with zf.open(json_names[0], "r") as member:
                return json.load(member)
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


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
                if ext.lower() not in _IMAGE_EXTS:
                    continue
                if stem.isdigit():
                    img_id = int(stem)
                    if img_id not in index:
                        index[img_id] = os.path.join(current_root, fname)
    return index
