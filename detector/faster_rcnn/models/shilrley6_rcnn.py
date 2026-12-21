from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models import resnet101
from torchvision.ops import nms, roi_align


PIXEL_MEANS_BGR = (102.9801, 115.9465, 122.7717)
BBOX_NORMALIZE_STDS = (0.1, 0.1, 0.2, 0.2)


def load_objects_vocab(vocab_path: str | Path) -> list[str]:
    classes = ["__background__"]
    with Path(vocab_path).open("r", encoding="utf-8") as f:
        for line in f:
            name = line.split(",")[0].strip().lower()
            if name:
                classes.append(name)
    return classes


def _whctrs(anchor: np.ndarray):
    w = anchor[2] - anchor[0] + 1.0
    h = anchor[3] - anchor[1] + 1.0
    x_ctr = anchor[0] + 0.5 * (w - 1.0)
    y_ctr = anchor[1] + 0.5 * (h - 1.0)
    return w, h, x_ctr, y_ctr


def _mkanchors(ws: np.ndarray, hs: np.ndarray, x_ctr: float, y_ctr: float) -> np.ndarray:
    ws = ws[:, np.newaxis]
    hs = hs[:, np.newaxis]
    return np.hstack(
        (
            x_ctr - 0.5 * (ws - 1.0),
            y_ctr - 0.5 * (hs - 1.0),
            x_ctr + 0.5 * (ws - 1.0),
            y_ctr + 0.5 * (hs - 1.0),
        )
    )


def _ratio_enum(anchor: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    w, h, x_ctr, y_ctr = _whctrs(anchor)
    size = w * h
    size_ratios = size / ratios
    ws = np.round(np.sqrt(size_ratios))
    hs = np.round(ws * ratios)
    return _mkanchors(ws, hs, x_ctr, y_ctr)


def _scale_enum(anchor: np.ndarray, scales: np.ndarray) -> np.ndarray:
    w, h, x_ctr, y_ctr = _whctrs(anchor)
    ws = w * scales
    hs = h * scales
    return _mkanchors(ws, hs, x_ctr, y_ctr)


def generate_base_anchors(
    base_size: int = 16,
    ratios: tuple[float, ...] = (0.5, 1.0, 2.0),
    scales: tuple[int, ...] = (4, 8, 16, 32),
) -> np.ndarray:
    base_anchor = np.array([1.0, 1.0, float(base_size), float(base_size)]) - 1.0
    ratio_anchors = _ratio_enum(base_anchor, np.array(ratios, dtype=np.float32))
    anchors = np.vstack(
        [_scale_enum(ratio_anchors[i, :], np.array(scales, dtype=np.float32)) for i in range(ratio_anchors.shape[0])]
    )
    return anchors.astype(np.float32)


def _bbox_transform_inv_caffe(boxes: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return deltas.new_zeros((0, deltas.shape[1]))

    widths = boxes[:, 2] - boxes[:, 0] + 1.0
    heights = boxes[:, 3] - boxes[:, 1] + 1.0
    ctr_x = boxes[:, 0] + 0.5 * widths
    ctr_y = boxes[:, 1] + 0.5 * heights

    dx = deltas[:, 0::4]
    dy = deltas[:, 1::4]
    dw = deltas[:, 2::4].clamp(max=4.135)
    dh = deltas[:, 3::4].clamp(max=4.135)

    pred_ctr_x = dx * widths[:, None] + ctr_x[:, None]
    pred_ctr_y = dy * heights[:, None] + ctr_y[:, None]
    pred_w = torch.exp(dw) * widths[:, None]
    pred_h = torch.exp(dh) * heights[:, None]

    pred_boxes = torch.zeros_like(deltas)
    pred_boxes[:, 0::4] = pred_ctr_x - 0.5 * pred_w
    pred_boxes[:, 1::4] = pred_ctr_y - 0.5 * pred_h
    pred_boxes[:, 2::4] = pred_ctr_x + 0.5 * pred_w
    pred_boxes[:, 3::4] = pred_ctr_y + 0.5 * pred_h
    return pred_boxes


def _clip_boxes_caffe(boxes: torch.Tensor, im_h: int, im_w: int) -> torch.Tensor:
    out = boxes.clone()
    out[:, 0::4] = out[:, 0::4].clamp(min=0.0, max=float(im_w - 1))
    out[:, 1::4] = out[:, 1::4].clamp(min=0.0, max=float(im_h - 1))
    out[:, 2::4] = out[:, 2::4].clamp(min=0.0, max=float(im_w - 1))
    out[:, 3::4] = out[:, 3::4].clamp(min=0.0, max=float(im_h - 1))
    return out


class _Shilrley6RPN(nn.Module):
    def __init__(self, din: int = 1024, num_anchors: int = 12) -> None:
        super().__init__()
        self.din = din
        self.num_anchors = num_anchors
        self.RPN_Conv = nn.Conv2d(din, 512, kernel_size=3, stride=1, padding=1, bias=True)
        self.RPN_cls_score = nn.Conv2d(512, num_anchors * 2, kernel_size=1, stride=1, padding=0)
        self.RPN_bbox_pred = nn.Conv2d(512, num_anchors * 4, kernel_size=1, stride=1, padding=0)

    def forward(
        self,
        base_feat: torch.Tensor,
        im_h: int,
        im_w: int,
        base_anchors: torch.Tensor,
        feat_stride: int = 16,
        pre_nms_top_n: int = 6000,
        post_nms_top_n: int = 300,
        nms_thresh: float = 0.7,
        min_size: float = 16.0,
    ) -> torch.Tensor:
        rpn_conv1 = F.relu(self.RPN_Conv(base_feat), inplace=True)
        rpn_cls_score = self.RPN_cls_score(rpn_conv1)

        b, _, fh, fw = rpn_cls_score.shape
        rpn_cls_score_reshape = rpn_cls_score.view(b, 2, self.num_anchors * fh, fw)
        rpn_cls_prob_reshape = F.softmax(rpn_cls_score_reshape, dim=1)
        rpn_cls_prob = rpn_cls_prob_reshape.view(b, 2 * self.num_anchors, fh, fw)
        rpn_bbox_pred = self.RPN_bbox_pred(rpn_conv1)

        scores = rpn_cls_prob[0, self.num_anchors :, :, :].permute(1, 2, 0).reshape(-1)
        bbox_deltas = rpn_bbox_pred[0].permute(1, 2, 0).reshape(-1, 4)

        device = base_feat.device
        shift_x = torch.arange(0, fw, device=device, dtype=torch.float32) * feat_stride
        shift_y = torch.arange(0, fh, device=device, dtype=torch.float32) * feat_stride
        shift_y_grid, shift_x_grid = torch.meshgrid(shift_y, shift_x, indexing="ij")
        shifts = torch.stack(
            (shift_x_grid.reshape(-1), shift_y_grid.reshape(-1), shift_x_grid.reshape(-1), shift_y_grid.reshape(-1)),
            dim=1,
        )
        anchors = (shifts.unsqueeze(1) + base_anchors.unsqueeze(0)).reshape(-1, 4)

        proposals = _bbox_transform_inv_caffe(anchors, bbox_deltas)
        proposals = _clip_boxes_caffe(proposals, im_h, im_w)

        ws = proposals[:, 2] - proposals[:, 0] + 1.0
        hs = proposals[:, 3] - proposals[:, 1] + 1.0
        keep = (ws >= min_size) & (hs >= min_size)
        proposals = proposals[keep]
        scores = scores[keep]

        order = torch.argsort(scores, descending=True)
        if pre_nms_top_n > 0:
            order = order[:pre_nms_top_n]
        proposals = proposals[order]
        scores = scores[order]

        keep_nms = nms(proposals, scores, nms_thresh)
        if post_nms_top_n > 0:
            keep_nms = keep_nms[:post_nms_top_n]
        return proposals[keep_nms]


class Shilrley6FasterRCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 1601,
        pooling_size: int = 7,
        pooling_mode: str = "align",
        class_agnostic: bool = False,
        anchor_scales: tuple[int, ...] = (4, 8, 16, 32),
        anchor_ratios: tuple[float, ...] = (0.5, 1.0, 2.0),
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pooling_size = int(pooling_size)
        self.pooling_mode = str(pooling_mode)
        self.class_agnostic = bool(class_agnostic)

        resnet = resnet101(weights=None)
        self.RCNN_base = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
        )
        self.RCNN_top = nn.Sequential(resnet.layer4)
        self.RCNN_rpn = _Shilrley6RPN(
            din=1024, num_anchors=len(anchor_scales) * len(anchor_ratios)
        )
        self.RCNN_cls_score = nn.Linear(2048, self.num_classes)
        bbox_out = 4 if self.class_agnostic else 4 * self.num_classes
        self.RCNN_bbox_pred = nn.Linear(2048, bbox_out)

        base_anchors = generate_base_anchors(
            base_size=16, ratios=anchor_ratios, scales=anchor_scales
        )
        self.register_buffer("base_anchors", torch.from_numpy(base_anchors), persistent=False)

    def _pool_rois(self, base_feat: torch.Tensor, rois_xyxy: torch.Tensor) -> torch.Tensor:
        batch_inds = rois_xyxy.new_zeros((rois_xyxy.shape[0], 1))
        rois = torch.cat([batch_inds, rois_xyxy], dim=1)
        if self.pooling_mode == "align":
            pooled = roi_align(
                base_feat,
                rois,
                output_size=(self.pooling_size + 1, self.pooling_size + 1),
                spatial_scale=1.0 / 16.0,
                sampling_ratio=2,
                aligned=False,
            )
            return F.avg_pool2d(pooled, kernel_size=2, stride=1)
        return roi_align(
            base_feat,
            rois,
            output_size=(self.pooling_size, self.pooling_size),
            spatial_scale=1.0 / 16.0,
            sampling_ratio=0,
            aligned=False,
        )

    @staticmethod
    def preprocess_pil(
        image: Image.Image,
        target_size: int = 600,
        max_size: int = 1000,
    ) -> tuple[torch.Tensor, float, tuple[int, int]]:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        bgr = rgb[:, :, ::-1] - np.array(PIXEL_MEANS_BGR, dtype=np.float32).reshape(1, 1, 3)
        im_h, im_w = bgr.shape[:2]
        im_size_min = min(im_h, im_w)
        im_size_max = max(im_h, im_w)
        im_scale = float(target_size) / float(im_size_min)
        if round(im_scale * im_size_max) > max_size:
            im_scale = float(max_size) / float(im_size_max)
        new_w = max(1, int(round(im_w * im_scale)))
        new_h = max(1, int(round(im_h * im_scale)))

        tensor = torch.from_numpy(np.ascontiguousarray(bgr)).permute(2, 0, 1).unsqueeze(0)
        tensor = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False)
        return tensor, im_scale, (im_h, im_w)

    @torch.inference_mode()
    def extract_features_for_boxes(
        self,
        image: Image.Image,
        boxes_xyxy: np.ndarray | torch.Tensor,
        target_size: int = 600,
        max_size: int = 1000,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        img_tensor, im_scale, _ = self.preprocess_pil(
            image, target_size=target_size, max_size=max_size
        )
        img_tensor = img_tensor.to(device)
        if not torch.is_tensor(boxes_xyxy):
            boxes_t = torch.tensor(boxes_xyxy, dtype=torch.float32, device=device)
        else:
            boxes_t = boxes_xyxy.to(device=device, dtype=torch.float32)
        if boxes_t.numel() == 0:
            return torch.zeros((0, 2048), dtype=torch.float32, device=device)

        scaled_boxes = boxes_t * im_scale
        base_feat = self.RCNN_base(img_tensor)
        pooled_feat = self._pool_rois(base_feat, scaled_boxes)
        feats_2048 = self.RCNN_top(pooled_feat).mean(3).mean(2)
        return feats_2048

    @torch.inference_mode()
    def detect_and_extract(
        self,
        image: Image.Image,
        conf_thresh: float = 0.2,
        nms_thresh: float = 0.3,
        min_boxes: int = 0,
        max_boxes: int = 100,
        target_size: int = 600,
        max_size: int = 1000,
    ) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        img_tensor, im_scale, (orig_h, orig_w) = self.preprocess_pil(
            image, target_size=target_size, max_size=max_size
        )
        img_tensor = img_tensor.to(device)
        _, _, proc_h, proc_w = img_tensor.shape

        base_feat = self.RCNN_base(img_tensor)
        proposals = self.RCNN_rpn(
            base_feat,
            im_h=proc_h,
            im_w=proc_w,
            base_anchors=self.base_anchors,
            min_size=16.0 * im_scale,
        )
        if proposals.numel() == 0:
            return {
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros((0,), dtype=torch.int64, device=device),
                "scores": torch.zeros((0,), device=device),
                "features": torch.zeros((0, 2048), device=device),
            }

        pooled_feat = self._pool_rois(base_feat, proposals)
        feats_2048 = self.RCNN_top(pooled_feat).mean(3).mean(2)

        cls_score = self.RCNN_cls_score(feats_2048)
        cls_prob = F.softmax(cls_score, dim=1)
        bbox_pred = self.RCNN_bbox_pred(feats_2048)

        stds = torch.tensor(BBOX_NORMALIZE_STDS, device=device, dtype=bbox_pred.dtype)
        if self.class_agnostic:
            deltas = bbox_pred * stds
        else:
            deltas = bbox_pred.view(-1, self.num_classes, 4) * stds.view(1, 1, 4)
            deltas = deltas.view(-1, self.num_classes * 4)

        pred_boxes_scaled = _bbox_transform_inv_caffe(proposals, deltas)
        pred_boxes = pred_boxes_scaled / im_scale
        pred_boxes = _clip_boxes_caffe(pred_boxes, orig_h, orig_w)

        max_conf = torch.zeros(proposals.shape[0], device=device, dtype=cls_prob.dtype)
        best_cls = torch.zeros(proposals.shape[0], device=device, dtype=torch.int64)
        best_boxes = torch.zeros((proposals.shape[0], 4), device=device, dtype=pred_boxes.dtype)

        score_floor = float(conf_thresh) if min_boxes == 0 else 0.01
        for cls_id in range(1, self.num_classes):
            c_scores = cls_prob[:, cls_id]
            keep = torch.where(c_scores > score_floor)[0]
            if keep.numel() == 0:
                continue
            if self.class_agnostic:
                c_boxes = pred_boxes[keep]
            else:
                c_boxes = pred_boxes[keep, cls_id * 4 : (cls_id + 1) * 4]
            c_scores_k = c_scores[keep]
            keep_nms = nms(c_boxes, c_scores_k, nms_thresh)
            kept_idx = keep[keep_nms]
            better = c_scores[kept_idx] > max_conf[kept_idx]
            upd_idx = kept_idx[better]
            max_conf[upd_idx] = c_scores[upd_idx]
            best_cls[upd_idx] = cls_id
            best_boxes[upd_idx] = c_boxes[keep_nms][better]

        valid_mask = max_conf > 0
        valid_idx = torch.where(valid_mask)[0]
        if valid_idx.numel() == 0:
            return {
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros((0,), dtype=torch.int64, device=device),
                "scores": torch.zeros((0,), device=device),
                "features": torch.zeros((0, 2048), device=device),
            }

        order = valid_idx[torch.argsort(max_conf[valid_idx], descending=True)]
        above = order[max_conf[order] > conf_thresh]
        if min_boxes > 0 and above.numel() < min_boxes:
            selected = order[:min_boxes]
        else:
            selected = above
        if max_boxes > 0:
            selected = selected[:max_boxes]

        return {
            "boxes": best_boxes[selected],
            "labels": best_cls[selected],
            "scores": max_conf[selected],
            "features": feats_2048[selected],
        }


def is_shilrley6_checkpoint(ckpt: dict[str, Any]) -> bool:
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else {}
    return isinstance(sd, dict) and any(k.startswith("RCNN_base.") for k in sd)


def load_shilrley6_detector(
    checkpoint_path: str | Path,
    vocab_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Shilrley6FasterRCNN, dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    num_classes = int(sd["RCNN_cls_score.weight"].shape[0])
    pooling_mode = str(ckpt.get("pooling_mode", "align")) if isinstance(ckpt, dict) else "align"
    class_agnostic = bool(ckpt.get("class_agnostic", False)) if isinstance(ckpt, dict) else False

    model = Shilrley6FasterRCNN(
        num_classes=num_classes,
        pooling_size=7,
        pooling_mode=pooling_mode,
        class_agnostic=class_agnostic,
    )
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()

    if vocab_path and Path(vocab_path).is_file():
        objects = load_objects_vocab(vocab_path)
    else:
        objects = ["__background__"] + [f"class_{i}" for i in range(1, num_classes)]
    vocab = {"objects": objects, "attributes": []}
    return model, vocab, ckpt if isinstance(ckpt, dict) else {"model": sd}


def load_detector_checkpoint(
    checkpoint_path: str | Path,
    config_fallback: dict[str, Any] | None = None,
    vocab_fallback: dict[str, Any] | None = None,
    vocab_txt_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Shilrley6FasterRCNN, dict[str, Any], dict[str, Any], dict[str, Any]]:
    default_vocab_txt = Path(__file__).resolve().parents[2] / "assets" / "objects_vocab.txt"
    vpath = vocab_txt_path if vocab_txt_path else (default_vocab_txt if default_vocab_txt.is_file() else None)
    model, vocab, raw_ckpt = load_shilrley6_detector(
        checkpoint_path, vocab_path=vpath, device=device
    )
    if vocab_fallback and len(vocab["objects"]) <= 1:
        vocab = vocab_fallback
    return model, vocab, dict(config_fallback or {}), raw_ckpt


def run_detector_on_pil(
    model: Shilrley6FasterRCNN,
    image: Image.Image,
    conf_thresh: float = 0.2,
    nms_thresh: float = 0.3,
    min_boxes: int = 0,
    max_boxes: int = 100,
    amp_enabled: bool = False,
) -> dict[str, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=amp_enabled):
        return model.detect_and_extract(
            image,
            conf_thresh=conf_thresh,
            nms_thresh=nms_thresh,
            min_boxes=min_boxes,
            max_boxes=max_boxes,
        )
