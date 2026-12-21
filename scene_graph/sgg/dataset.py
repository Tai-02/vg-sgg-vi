from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from .utils import load_jsonl


def compute_pair_spatial(sb: list[float], ob: list[float], width: float, height: float) -> torch.Tensor:
    w = max(1.0, float(width))
    h = max(1.0, float(height))

    def _norm(box):
        bx, by, bw, bh = map(float, box)
        return [
            bx / w,
            by / h,
            bw / w,
            bh / h,
            (bx + 0.5 * bw) / w,
            (by + 0.5 * bh) / h,
        ]

    a = _norm(sb)
    b = _norm(ob)
    ix = max(0.0, min(sb[0] + sb[2], ob[0] + ob[2]) - max(sb[0], ob[0]))
    iy = max(0.0, min(sb[1] + sb[3], ob[1] + ob[3]) - max(sb[1], ob[1]))
    inter = ix * iy
    area1 = max(1.0, float(sb[2]) * float(sb[3]))
    area2 = max(1.0, float(ob[2]) * float(ob[3]))
    iou = inter / max(1.0, area1 + area2 - inter)
    return torch.tensor(
        a[:4] + b[:4] + [b[4] - a[4], b[5] - a[5], area1 / area2, iou],
        dtype=torch.float32,
    )


class SGGPairDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        feature_dir: str | Path,
        image_index: dict[int, str] | None = None,
        visual_dim: int = 2048,
        limit: int = 0,
        cache_size: int = 2048,
    ) -> None:
        self.feature_dir = Path(feature_dir)
        self.image_index = image_index or {}
        self.visual_dim = int(visual_dim)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()

        raw_rows = load_jsonl(jsonl_path, limit=limit)
        self.rows = [
            r for r in raw_rows if (self.feature_dir / f"{int(r['image_id'])}.pt").is_file()
        ]
        self._dim_cache: dict[int, tuple[int, int]] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _load_image_features(self, image_id: int) -> dict[str, Any]:
        cached = self._cache.get(image_id)
        if cached is not None:
            self._cache.move_to_end(image_id)
            return cached
        payload = torch.load(
            self.feature_dir / f"{image_id}.pt", map_location="cpu", weights_only=False
        )
        self._cache[image_id] = payload
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return payload

    def _get_image_size(self, image_id: int, payload: dict[str, Any]) -> tuple[int, int]:
        if "image_w" in payload and "image_h" in payload:
            return int(payload["image_w"]), int(payload["image_h"])
        if image_id in self._dim_cache:
            return self._dim_cache[image_id]
        img_path = self.image_index.get(image_id)
        if img_path:
            with Image.open(img_path) as im:
                w, h = im.size
            self._dim_cache[image_id] = (w, h)
            return w, h
        return 600, 600

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        iid = int(row["image_id"])
        sid = int(row["subject_id"])
        oid = int(row["object_id"])

        payload = self._load_image_features(iid)
        obj_map: dict[int, int] = payload["object_id_to_idx"]
        obj_feats: torch.Tensor = payload["object_features"]

        s_pos = obj_map.get(sid)
        o_pos = obj_map.get(oid)
        s_feat = obj_feats[s_pos].float() if s_pos is not None else torch.zeros(self.visual_dim)
        o_feat = obj_feats[o_pos].float() if o_pos is not None else torch.zeros(self.visual_dim)

        union_map: dict[tuple[int, int], int] = payload.get("pair_to_union_idx") or {}
        u_pos = union_map.get((sid, oid))
        if u_pos is not None:
            u_feat = payload["union_features"][u_pos].float()
        else:
            u_feat = 0.5 * (s_feat + o_feat)

        visual = torch.stack([s_feat, o_feat, u_feat], dim=0)
        img_w, img_h = self._get_image_size(iid, payload)
        spatial = compute_pair_spatial(row["sb"], row["ob"], img_w, img_h)

        return {
            "visual": visual,
            "spatial": spatial,
            "subject": torch.tensor(int(row["subject_id_vocab"]), dtype=torch.int64),
            "object": torch.tensor(int(row["object_id_vocab"]), dtype=torch.int64),
            "target": torch.tensor(int(row["predicate_id"]), dtype=torch.int64),
            "image_id": iid,
            "subject_id": sid,
            "object_id": oid,
        }


def collate_sgg_pairs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "visual": torch.stack([x["visual"] for x in batch]),
        "spatial": torch.stack([x["spatial"] for x in batch]),
        "subject": torch.stack([x["subject"] for x in batch]),
        "object": torch.stack([x["object"] for x in batch]),
        "target": torch.stack([x["target"] for x in batch]),
        "image_id": [x["image_id"] for x in batch],
        "subject_id": [x["subject_id"] for x in batch],
        "object_id": [x["object_id"] for x in batch],
    }
