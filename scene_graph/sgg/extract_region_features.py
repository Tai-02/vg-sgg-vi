import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm

from .utils import load_jsonl


def _xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = map(float, box)
    return [x, y, x + max(1.0, w), y + max(1.0, h)]


def _union_xyxy(sb: list[float], ob: list[float]) -> list[float]:
    s = _xywh_to_xyxy(sb)
    o = _xywh_to_xyxy(ob)
    return [min(s[0], o[0]), min(s[1], o[1]), max(s[2], o[2]), max(s[3], o[3])]


@torch.inference_mode()
def extract_sgg_features_for_split(
    detector_model: Any,
    objects_jsonl: str | Path,
    rels_jsonl: str | Path,
    image_index: dict[int, str],
    out_dir: str | Path,
    include_all_pairs: bool = False,
    max_objects_per_image: int = 0,
    limit_images: int = 0,
    target_size: int = 600,
    max_size: int = 1000,
    amp_enabled: bool = True,
) -> dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = next(detector_model.parameters()).device
    use_amp = bool(amp_enabled and device.type == "cuda")

    obj_rows = load_jsonl(objects_jsonl)
    rel_rows = load_jsonl(rels_jsonl)

    rels_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rel_rows:
        rels_by_img[int(r["image_id"])].append(r)

    n_processed = 0
    n_skipped = 0
    n_objects_total = 0
    n_unions_total = 0

    for item in tqdm(obj_rows, desc=f"Extract SGG features ({Path(rels_jsonl).stem})"):
        if limit_images > 0 and n_processed >= limit_images:
            break
        iid = int(item["image_id"])
        img_path = image_index.get(iid)
        if not img_path:
            n_skipped += 1
            continue

        objs = item.get("objects", [])
        if max_objects_per_image > 0:
            objs = objs[:max_objects_per_image]
        if not objs:
            continue

        obj_ids: list[int] = []
        obj_boxes_xyxy: list[list[float]] = []
        obj_box_map: dict[int, list[float]] = {}
        for o in objs:
            oid = int(o["object_id"])
            obj_ids.append(oid)
            obj_boxes_xyxy.append(_xywh_to_xyxy(o["box"]))
            obj_box_map[oid] = o["box"]

        pair_keys: list[tuple[int, int]] = []
        union_boxes_xyxy: list[list[float]] = []
        seen_pairs: set[tuple[int, int]] = set()

        for r in rels_by_img.get(iid, []):
            sid, oid = int(r["subject_id"]), int(r["object_id"])
            if (sid, oid) in seen_pairs:
                continue
            seen_pairs.add((sid, oid))
            pair_keys.append((sid, oid))
            union_boxes_xyxy.append(_union_xyxy(r["sb"], r["ob"]))

        if include_all_pairs:
            for s_obj in objs:
                for o_obj in objs:
                    sid, oid = int(s_obj["object_id"]), int(o_obj["object_id"])
                    if sid == oid or (sid, oid) in seen_pairs:
                        continue
                    seen_pairs.add((sid, oid))
                    pair_keys.append((sid, oid))
                    union_boxes_xyxy.append(_union_xyxy(s_obj["box"], o_obj["box"]))

        all_boxes = obj_boxes_xyxy + union_boxes_xyxy
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            img_w, img_h = rgb.size

        with torch.amp.autocast("cuda", enabled=use_amp):
            feats = detector_model.extract_features_for_boxes(
                rgb, all_boxes, target_size=target_size, max_size=max_size
            )
        feats_fp16 = feats.detach().cpu().half()

        n_obj = len(obj_ids)
        obj_feats = feats_fp16[:n_obj]
        union_feats = feats_fp16[n_obj:]

        payload = {
            "image_id": iid,
            "image_w": img_w,
            "image_h": img_h,
            "object_id_to_idx": {oid: idx for idx, oid in enumerate(obj_ids)},
            "object_features": obj_feats,
            "pair_to_union_idx": {pair: idx for idx, pair in enumerate(pair_keys)},
            "union_features": union_feats,
        }
        torch.save(payload, out / f"{iid}.pt")
        n_processed += 1
        n_objects_total += n_obj
        n_unions_total += len(pair_keys)

    return {
        "images_extracted": n_processed,
        "images_skipped": n_skipped,
        "objects_extracted": n_objects_total,
        "unions_extracted": n_unions_total,
    }
