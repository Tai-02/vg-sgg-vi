from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def merge_dict(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dict(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_path(path_value: str | Path, base_dir: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (Path(base_dir) / p)


def resolve_existing_file(
    path_value: str | Path,
    search_roots: list[str | Path],
) -> Path:
    p = Path(path_value)
    if p.is_file():
        return p
    if not p.is_absolute():
        for root in search_roots:
            cand = Path(root) / p
            if cand.is_file():
                return cand
    return p


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if overrides:
        cfg = merge_dict(cfg, overrides)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
