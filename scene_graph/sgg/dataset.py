import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .utils import build_feature_index, load_jsonl


def _normalize_boxes(boxes_xyxy: torch.Tensor, width: int, height: int) -> torch.Tensor:
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    scale = torch.tensor([w, h, w, h], dtype=torch.float32)
    normed = boxes_xyxy.float() / scale
    normed[:, 0::2] = normed[:, 0::2].clamp(0.0, 1.0)
    normed[:, 1::2] = normed[:, 1::2].clamp(0.0, 1.0)
    return normed


def _jitter_boxes(boxes_norm: torch.Tensor, std: float) -> torch.Tensor:
    if std <= 0.0 or boxes_norm.numel() == 0:
        return boxes_norm
    wh = torch.stack(
        [
            (boxes_norm[:, 2] - boxes_norm[:, 0]).clamp(min=1e-3),
            (boxes_norm[:, 3] - boxes_norm[:, 1]).clamp(min=1e-3),
        ],
        dim=-1,
    )
    noise = torch.randn_like(boxes_norm) * std
    jittered = boxes_norm + noise * wh.repeat(1, 2)
    jittered = jittered.clamp(0.0, 1.0)
    x1 = torch.minimum(jittered[:, 0], jittered[:, 2])
    y1 = torch.minimum(jittered[:, 1], jittered[:, 3])
    x2 = torch.maximum(jittered[:, 0], jittered[:, 2]).clamp(min=x1 + 1e-3)
    y2 = torch.maximum(jittered[:, 1], jittered[:, 3]).clamp(min=y1 + 1e-3)
    return torch.stack([x1, y1, x2.clamp(max=1.0), y2.clamp(max=1.0)], dim=-1)


class SGGSceneDataset(Dataset):
    def __init__(
        self,
        objects_jsonl: str | Path,
        feature_dir: str | Path | dict[int, str],
        train: bool = True,
        neg_pos_ratio: int = 3,
        max_pairs_per_image: int = 64,
        box_jitter_std: float = 0.03,
        limit: int = 0,
    ) -> None:
        # Nhận thư mục (quét đệ quy) hoặc index {image_id: path} đã quét sẵn
        self.feature_index = (
            feature_dir if isinstance(feature_dir, dict) else build_feature_index([feature_dir])
        )
        self.train = bool(train)
        self.neg_pos_ratio = int(neg_pos_ratio)
        self.max_pairs_per_image = int(max_pairs_per_image)
        self.box_jitter_std = float(box_jitter_std) if train else 0.0

        raw_rows = load_jsonl(objects_jsonl)
        self.rows: list[dict[str, Any]] = []
        for r in raw_rows:
            iid = int(r["image_id"])
            if iid in self.feature_index:
                self.rows.append(r)
                if limit > 0 and len(self.rows) >= limit:
                    break

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        iid = int(self.rows[index]["image_id"])
        payload = torch.load(
            self.feature_index[iid], map_location="cpu", weights_only=False
        )

        node_feats = payload["node_features"].float()
        node_boxes_xyxy = payload["node_boxes"].float()
        det_scores = payload["node_det_scores"].float()
        gt_obj_labels = payload["node_gt_labels"].long()
        matched_triples = payload["matched_triples"].long()

        img_w = int(payload["image_w"])
        img_h = int(payload["image_h"])
        node_boxes = _normalize_boxes(node_boxes_xyxy, img_w, img_h)
        if self.train and self.box_jitter_std > 0:
            node_boxes = _jitter_boxes(node_boxes, self.box_jitter_std)

        n_nodes = node_feats.shape[0]
        pos_list = matched_triples.tolist() if matched_triples.numel() > 0 else []
        pos_set = {(s, o) for s, o, _ in pos_list}

        if self.train and self.max_pairs_per_image > 0 and len(pos_list) > self.max_pairs_per_image:
            pos_list = random.sample(pos_list, self.max_pairs_per_image)

        neg_candidates: list[list[int]] = []
        if n_nodes >= 2:
            for i in range(n_nodes):
                for j in range(n_nodes):
                    if i != j and (i, j) not in pos_set:
                        neg_candidates.append([i, j, 0])

        max_neg = max(len(pos_list), 1) * max(0, self.neg_pos_ratio)
        if self.max_pairs_per_image > 0:
            max_neg = min(max_neg, max(0, self.max_pairs_per_image - len(pos_list)))
        if len(neg_candidates) > max_neg:
            neg_list = random.sample(neg_candidates, max_neg) if self.train else neg_candidates[:max_neg]
        else:
            neg_list = neg_candidates

        all_pairs = pos_list + neg_list
        if all_pairs:
            pairs_t = torch.tensor(all_pairs, dtype=torch.int64)
        else:
            pairs_t = torch.zeros((0, 3), dtype=torch.int64)

        return {
            "image_id": iid,
            "node_features": node_feats,
            "node_boxes": node_boxes,
            "node_boxes_xyxy": node_boxes_xyxy,
            "det_scores": det_scores,
            "gt_obj_labels": gt_obj_labels,
            "pairs": pairs_t,
            "gt_boxes": payload.get("gt_boxes", torch.zeros((0, 4), dtype=torch.float32)),
            "gt_labels": payload.get("gt_labels", torch.zeros((0,), dtype=torch.int64)),
            "gt_triples": payload.get("gt_triples", torch.zeros((0, 3), dtype=torch.int64)),
        }


def collate_sgg_scenes(batch: list[dict[str, Any]]) -> dict[str, Any]:
    b = len(batch)
    max_n = max(max(1, x["node_features"].shape[0]) for x in batch)
    feat_dim = batch[0]["node_features"].shape[1]

    obj_visual = torch.zeros((b, max_n, feat_dim), dtype=torch.float32)
    obj_boxes = torch.zeros((b, max_n, 4), dtype=torch.float32)
    det_scores = torch.zeros((b, max_n), dtype=torch.float32)
    gt_obj_labels = torch.full((b, max_n), -100, dtype=torch.int64)
    obj_mask = torch.zeros((b, max_n), dtype=torch.bool)

    pair_b: list[torch.Tensor] = []
    pair_s: list[torch.Tensor] = []
    pair_o: list[torch.Tensor] = []
    pair_y: list[torch.Tensor] = []

    for i, item in enumerate(batch):
        n = item["node_features"].shape[0]
        if n > 0:
            obj_visual[i, :n] = item["node_features"]
            obj_boxes[i, :n] = item["node_boxes"]
            det_scores[i, :n] = item["det_scores"]
            gt_obj_labels[i, :n] = item["gt_obj_labels"]
            obj_mask[i, :n] = True

        p_t = item["pairs"]
        if p_t.numel() > 0:
            pair_b.append(torch.full((p_t.shape[0],), i, dtype=torch.int64))
            pair_s.append(p_t[:, 0])
            pair_o.append(p_t[:, 1])
            pair_y.append(p_t[:, 2])

    if pair_b:
        pb = torch.cat(pair_b, dim=0)
        ps = torch.cat(pair_s, dim=0)
        po = torch.cat(pair_o, dim=0)
        py = torch.cat(pair_y, dim=0)
    else:
        pb = torch.zeros((0,), dtype=torch.int64)
        ps = torch.zeros((0,), dtype=torch.int64)
        po = torch.zeros((0,), dtype=torch.int64)
        py = torch.zeros((0,), dtype=torch.int64)

    return {
        "image_ids": [x["image_id"] for x in batch],
        "obj_visual": obj_visual,
        "obj_boxes": obj_boxes,
        "obj_boxes_xyxy": [x["node_boxes_xyxy"] for x in batch],
        "det_scores": det_scores,
        "gt_obj_labels": gt_obj_labels,
        "obj_mask": obj_mask,
        "pair_batch_idx": pb,
        "pair_subj_idx": ps,
        "pair_obj_idx": po,
        "pair_targets": py,
        "gt_boxes": [x["gt_boxes"] for x in batch],
        "gt_labels": [x["gt_labels"] for x in batch],
        "gt_triples": [x["gt_triples"] for x in batch],
    }
