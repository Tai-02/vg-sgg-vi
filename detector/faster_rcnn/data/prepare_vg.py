import random
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..utils.io import (
    build_image_index,
    find_file,
    normalize_label,
    read_json_or_zip,
    save_json,
    seed_everything,
    write_jsonl,
)


def _load_alias_map(alias_path: str | Path | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not alias_path:
        return mapping
    path = Path(alias_path)
    if not path.is_file():
        return mapping
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = [normalize_label(p) for p in line.strip().split(",") if normalize_label(p)]
            if not parts:
                continue
            canonical = parts[0]
            for token in parts:
                mapping[token] = canonical
    return mapping


def _extract_primary_name(obj: dict[str, Any], alias_map: dict[str, str]) -> str:
    names = obj.get("names")
    raw = ""
    if isinstance(names, list) and names:
        raw = names[0]
    elif obj.get("name"):
        raw = obj.get("name")
    norm = normalize_label(raw)
    return alias_map.get(norm, norm)


def _parse_box(entry: dict[str, Any], min_box_size: float) -> list[float] | None:
    try:
        x = float(entry["x"])
        y = float(entry["y"])
        w = float(entry["w"])
        h = float(entry["h"])
    except (KeyError, TypeError, ValueError):
        return None
    if w < min_box_size or h < min_box_size:
        return None
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = max(x1 + min_box_size, x + w)
    y2 = max(y1 + min_box_size, y + h)
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def prepare_visual_genome(
    data_root: str | Path,
    out_dir: str | Path,
    image_dirs: list[str | Path] | None = None,
    objects_file: str = "objects.json",
    attributes_file: str = "attributes.json",
    image_data_file: str = "image_data.json",
    object_alias_file: str | None = None,
    attribute_alias_file: str | None = None,
    max_objects: int = 1600,
    max_attributes: int = 400,
    min_object_freq: int = 1,
    min_attribute_freq: int = 1,
    min_box_size: float = 1.0,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    require_existing_image: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    seed_everything(seed)
    root = Path(data_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    obj_aliases = _load_alias_map(object_alias_file)
    attr_aliases = _load_alias_map(attribute_alias_file)

    image_index: dict[int, str] = {}
    if image_dirs:
        image_index = build_image_index(image_dirs)

    img_meta: dict[int, tuple[int, int]] = {}
    try:
        img_data_path = find_file(root, image_data_file)
        for item in read_json_or_zip(img_data_path):
            iid = int(item["image_id"])
            w = int(item.get("width") or 0)
            h = int(item.get("height") or 0)
            if w > 0 and h > 0:
                img_meta[iid] = (w, h)
    except FileNotFoundError:
        pass

    objects_data = read_json_or_zip(find_file(root, objects_file))

    attr_by_img_obj: dict[tuple[int, int], list[str]] = {}
    try:
        attrs_path = find_file(root, attributes_file)
        attrs_data = read_json_or_zip(attrs_path)
        for img_entry in tqdm(attrs_data, desc="Parse VG attributes"):
            iid = int(img_entry["image_id"])
            for attr_obj in img_entry.get("attributes", []):
                oid = attr_obj.get("object_id")
                if oid is None:
                    continue
                cleaned_attrs: list[str] = []
                for raw_a in attr_obj.get("attributes") or []:
                    norm_a = normalize_label(raw_a)
                    norm_a = attr_aliases.get(norm_a, norm_a)
                    if norm_a:
                        cleaned_attrs.append(norm_a)
                if cleaned_attrs:
                    attr_by_img_obj[(iid, int(oid))] = list(dict.fromkeys(cleaned_attrs))
    except FileNotFoundError:
        pass

    raw_images: list[dict[str, Any]] = []
    obj_counter: Counter[str] = Counter()

    for img_entry in tqdm(objects_data, desc="Parse VG objects"):
        iid = int(img_entry["image_id"])
        if require_existing_image and image_index and iid not in image_index:
            continue

        dims = img_meta.get(iid)
        img_w, img_h = dims if dims else (None, None)

        seen_oid: set[int] = set()
        parsed_boxes: list[dict[str, Any]] = []

        for obj in img_entry.get("objects", []):
            oid = obj.get("object_id")
            if oid is not None:
                oid_int = int(oid)
                if oid_int in seen_oid:
                    continue
                seen_oid.add(oid_int)
            else:
                oid_int = -1

            label = _extract_primary_name(obj, obj_aliases)
            if not label:
                continue

            box = _parse_box(obj, min_box_size=min_box_size)
            if box is None:
                continue

            if img_w is not None and img_h is not None:
                box[0] = min(box[0], float(img_w - 1))
                box[1] = min(box[1], float(img_h - 1))
                box[2] = min(box[2], float(img_w))
                box[3] = min(box[3], float(img_h))
                if (box[2] - box[0]) < min_box_size or (box[3] - box[1]) < min_box_size:
                    continue

            attrs = attr_by_img_obj.get((iid, oid_int), [])
            obj_counter[label] += 1
            parsed_boxes.append({"box": box, "label": label, "attributes": attrs})

        if parsed_boxes:
            raw_images.append(
                {
                    "image_id": iid,
                    "width": img_w,
                    "height": img_h,
                    "items": parsed_boxes,
                }
            )

    kept_objects = [
        name for name, cnt in obj_counter.most_common() if cnt >= min_object_freq
    ]
    if max_objects > 0:
        kept_objects = kept_objects[:max_objects]
    obj_to_idx = {name: idx + 1 for idx, name in enumerate(kept_objects)}

    attr_counter: Counter[str] = Counter()
    for img in raw_images:
        for item in img["items"]:
            if item["label"] in obj_to_idx:
                for attr in item["attributes"]:
                    attr_counter[attr] += 1

    kept_attributes = [
        name for name, cnt in attr_counter.most_common() if cnt >= min_attribute_freq
    ]
    if max_attributes > 0:
        kept_attributes = kept_attributes[:max_attributes]
    attr_to_idx = {name: idx for idx, name in enumerate(kept_attributes)}

    filtered_rows: list[dict[str, Any]] = []
    total_boxes = 0
    total_attr_boxes = 0

    for img in raw_images:
        boxes: list[list[float]] = []
        labels: list[int] = []
        attributes: list[list[int]] = []

        for item in img["items"]:
            lbl_idx = obj_to_idx.get(item["label"])
            if lbl_idx is None:
                continue
            attr_indices = [
                attr_to_idx[a] for a in item["attributes"] if a in attr_to_idx
            ]
            boxes.append(item["box"])
            labels.append(lbl_idx)
            attributes.append(attr_indices)
            total_boxes += 1
            if attr_indices:
                total_attr_boxes += 1

        if boxes:
            filtered_rows.append(
                {
                    "image_id": img["image_id"],
                    "width": img["width"],
                    "height": img["height"],
                    "boxes": boxes,
                    "labels": labels,
                    "attributes": attributes,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(filtered_rows)

    n_total = len(filtered_rows)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    if n_total >= 3:
        n_train = max(1, n_train)
        n_val = max(1, min(n_val, n_total - n_train - 1))

    train_rows = filtered_rows[:n_train]
    val_rows = filtered_rows[n_train : n_train + n_val]
    test_rows = filtered_rows[n_train + n_val :]

    write_jsonl(train_rows, out / "train.jsonl")
    write_jsonl(val_rows, out / "val.jsonl")
    write_jsonl(test_rows, out / "test.jsonl")

    vocab = {
        "objects": ["__background__"] + kept_objects,
        "attributes": kept_attributes,
        "object_counts": {k: obj_counter[k] for k in kept_objects},
        "attribute_counts": {k: attr_counter[k] for k in kept_attributes},
    }
    save_json(vocab, out / "vocab.json")

    stats = {
        "total_images": n_total,
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "test_images": len(test_rows),
        "num_object_classes": len(kept_objects),
        "num_attribute_classes": len(kept_attributes),
        "total_boxes": total_boxes,
        "boxes_with_attributes": total_attr_boxes,
    }
    save_json(stats, out / "stats.json")
    return stats
