import random
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .utils import (
    build_image_index,
    find_file,
    normalize_label,
    read_json_or_zip,
    save_json,
    seed_everything,
    write_jsonl,
)


def _extract_obj_name(obj: dict[str, Any]) -> str:
    names = obj.get("names")
    raw = names[0] if isinstance(names, list) and names else obj.get("name")
    return normalize_label(raw)


def _extract_xywh(obj: dict[str, Any]) -> list[float] | None:
    try:
        x = float(obj.get("x", 0.0))
        y = float(obj.get("y", 0.0))
        w = float(obj.get("w", 0.0))
        h = float(obj.get("h", 0.0))
    except (TypeError, ValueError):
        return None
    if w < 1.0 or h < 1.0:
        return None
    return [round(max(0.0, x), 2), round(max(0.0, y), 2), round(w, 2), round(h, 2)]


def prepare_sgg_data(
    data_root: str | Path,
    out_dir: str | Path,
    image_dirs: list[str | Path] | None = None,
    objects_file: str = "objects.json",
    relationships_file: str = "relationships.json",
    max_objects: int = 150,
    max_predicates: int = 50,
    min_object_freq: int = 1,
    min_predicate_freq: int = 1,
    train_ratio: float = 0.85,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    seed_everything(seed)
    root = Path(data_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    image_index = build_image_index(image_dirs) if image_dirs else {}
    objects_raw = read_json_or_zip(find_file(root, objects_file))
    rels_raw = read_json_or_zip(find_file(root, relationships_file))

    obmap: dict[int, dict[int, dict[str, Any]]] = {}
    for entry in tqdm(objects_raw, desc="Parse SGG objects"):
        iid = int(entry["image_id"])
        if image_index and iid not in image_index:
            continue
        per_img: dict[int, dict[str, Any]] = {}
        for obj in entry.get("objects", []):
            oid = obj.get("object_id")
            if oid is None:
                continue
            name = _extract_obj_name(obj)
            box = _extract_xywh(obj)
            if name and box is not None:
                per_img[int(oid)] = {"object_id": int(oid), "name": name, "box": box}
        if per_img:
            obmap[iid] = per_img

    raw_rels: list[dict[str, Any]] = []
    obj_counter: Counter[str] = Counter()
    pred_counter: Counter[str] = Counter()

    for entry in tqdm(rels_raw, desc="Parse SGG relationships"):
        iid = int(entry["image_id"])
        if image_index and iid not in image_index:
            continue
        lookup = obmap.get(iid, {})
        for r in entry.get("relationships", []):
            s = r.get("subject") or {}
            o = r.get("object") or {}
            sid = s.get("object_id")
            oid = o.get("object_id")
            if sid is None or oid is None or int(sid) == int(oid):
                continue
            sid_int, oid_int = int(sid), int(oid)

            so = lookup.get(sid_int)
            if so is None:
                sn = _extract_obj_name(s)
                sb = _extract_xywh(s)
                if sn and sb is not None:
                    so = {"object_id": sid_int, "name": sn, "box": sb}
                    lookup[sid_int] = so
                    obmap[iid] = lookup
            oo = lookup.get(oid_int)
            if oo is None:
                on = _extract_obj_name(o)
                ob = _extract_xywh(o)
                if on and ob is not None:
                    oo = {"object_id": oid_int, "name": on, "box": ob}
                    lookup[oid_int] = oo
                    obmap[iid] = lookup

            pn = normalize_label(r.get("predicate"))
            if so is None or oo is None or not pn:
                continue

            obj_counter[so["name"]] += 1
            obj_counter[oo["name"]] += 1
            pred_counter[pn] += 1
            raw_rels.append(
                {
                    "image_id": iid,
                    "subject_id": sid_int,
                    "object_id": oid_int,
                    "subject_name": so["name"],
                    "object_name": oo["name"],
                    "predicate": pn,
                    "sb": so["box"],
                    "ob": oo["box"],
                }
            )

    kept_objects = [k for k, v in obj_counter.most_common() if v >= min_object_freq]
    if max_objects > 0:
        kept_objects = kept_objects[:max_objects]
    obj_to_idx = {name: i + 1 for i, name in enumerate(kept_objects)}

    kept_predicates = [k for k, v in pred_counter.most_common() if v >= min_predicate_freq]
    if max_predicates > 0:
        kept_predicates = kept_predicates[:max_predicates]
    pred_to_idx = {name: i + 1 for i, name in enumerate(kept_predicates)}

    rels_by_img: dict[int, list[dict[str, Any]]] = {}
    for r in raw_rels:
        s_idx = obj_to_idx.get(r["subject_name"])
        o_idx = obj_to_idx.get(r["object_name"])
        p_idx = pred_to_idx.get(r["predicate"])
        if s_idx is None or o_idx is None or p_idx is None:
            continue
        rels_by_img.setdefault(r["image_id"], []).append(
            {
                "image_id": r["image_id"],
                "subject_id": r["subject_id"],
                "object_id": r["object_id"],
                "subject_id_vocab": s_idx,
                "object_id_vocab": o_idx,
                "predicate_id": p_idx,
                "subject_name": r["subject_name"],
                "object_name": r["object_name"],
                "predicate": r["predicate"],
                "sb": r["sb"],
                "ob": r["ob"],
            }
        )

    image_ids = sorted(rels_by_img.keys())
    rng = random.Random(seed)
    rng.shuffle(image_ids)

    n_total = len(image_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    if n_total >= 3:
        n_train = max(1, n_train)
        n_val = max(1, min(n_val, n_total - n_train - 1))

    splits = {
        "train": image_ids[:n_train],
        "val": image_ids[n_train : n_train + n_val],
        "test": image_ids[n_train + n_val :],
    }

    split_counts: dict[str, int] = {}
    for split_name, ids in splits.items():
        rel_rows: list[dict[str, Any]] = []
        obj_rows: list[dict[str, Any]] = []
        for iid in ids:
            rel_rows.extend(rels_by_img[iid])
            kept_img_objs = []
            for oid, item in obmap.get(iid, {}).items():
                v_idx = obj_to_idx.get(item["name"])
                if v_idx is not None:
                    kept_img_objs.append(
                        {
                            "object_id": oid,
                            "object_id_vocab": v_idx,
                            "name": item["name"],
                            "box": item["box"],
                        }
                    )
            if kept_img_objs:
                obj_rows.append({"image_id": iid, "objects": kept_img_objs})

        write_jsonl(rel_rows, out / f"{split_name}.jsonl")
        write_jsonl(obj_rows, out / f"objects_{split_name}.jsonl")
        split_counts[f"{split_name}_images"] = len(ids)
        split_counts[f"{split_name}_relations"] = len(rel_rows)

    vocab = {
        "objects": ["__background__"] + kept_objects,
        "predicates": ["__no_relation__"] + kept_predicates,
        "object_counts": {k: obj_counter[k] for k in kept_objects},
        "predicate_counts": {k: pred_counter[k] for k in kept_predicates},
    }
    save_json(vocab, out / "vocab.json")
    stats = {
        "total_images": n_total,
        "num_objects": len(kept_objects),
        "num_predicates": len(kept_predicates),
        **split_counts,
    }
    save_json(stats, out / "stats.json")
    return stats
