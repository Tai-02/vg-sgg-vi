import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.detection import _utils as det_utils
from torchvision.ops import boxes as box_ops


class VGRoIHeads(nn.Module):

    def __init__(
        self,
        box_roi_pool: nn.Module,
        box_head: nn.Module,
        num_classes: int,
        num_attributes: int = 400,
        fg_iou_thresh: float = 0.5,
        bg_iou_thresh: float = 0.5,
        batch_size_per_image: int = 256,
        positive_fraction: float = 0.25,
        bbox_reg_weights: tuple[float, float, float, float] = (10.0, 10.0, 5.0, 5.0),
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        detections_per_img: int = 100,
        attr_obj_embed_dim: int = 256,
        attr_hidden_dim: int = 512,
        attr_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.box_roi_pool = box_roi_pool
        self.box_head = box_head
        self.num_classes = int(num_classes)
        self.num_attributes = int(num_attributes)
        self.attr_loss_weight = float(attr_loss_weight)

        in_dim = box_head.out_channels
        self.cls_score = nn.Linear(in_dim, self.num_classes)
        self.bbox_pred = nn.Linear(in_dim, self.num_classes * 4)

        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.constant_(self.cls_score.bias, 0.0)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.constant_(self.bbox_pred.bias, 0.0)

        if self.num_attributes > 0:
            self.obj_embed = nn.Embedding(self.num_classes, attr_obj_embed_dim)
            self.attr_fc = nn.Sequential(
                nn.Linear(in_dim + attr_obj_embed_dim, attr_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            )
            self.attr_score = nn.Linear(attr_hidden_dim, self.num_attributes)
            nn.init.normal_(self.attr_score.weight, std=0.01)
            nn.init.constant_(self.attr_score.bias, 0.0)
        else:
            self.obj_embed = None
            self.attr_fc = None
            self.attr_score = None

        self.proposal_matcher = det_utils.Matcher(
            fg_iou_thresh,
            bg_iou_thresh,
            allow_low_quality_matches=False,
        )
        self.fg_bg_sampler = det_utils.BalancedPositiveNegativeSampler(
            batch_size_per_image,
            positive_fraction,
        )
        self.box_coder = det_utils.BoxCoder(bbox_reg_weights)

        self.box_similarity = box_ops.box_iou
        self.score_thresh = float(score_thresh)
        self.nms_thresh = float(nms_thresh)
        self.detections_per_img = int(detections_per_img)

    def _predict_attributes(
        self, box_features: torch.Tensor, obj_labels: torch.Tensor
    ) -> torch.Tensor:
        obj_emb = self.obj_embed(obj_labels)
        hidden = self.attr_fc(torch.cat([box_features, obj_emb], dim=-1))
        return self.attr_score(hidden)

    @staticmethod
    def _add_gt_proposals(
        proposals: list[torch.Tensor], gt_boxes: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        return [
            torch.cat((prop, gt), dim=0) if gt.numel() > 0 else prop
            for prop, gt in zip(proposals, gt_boxes)
        ]

    def _select_training_samples(
        self,
        proposals: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
    ):
        gt_boxes = [t["boxes"] for t in targets]
        gt_labels = [t["labels"] for t in targets]
        proposals = self._add_gt_proposals(proposals, gt_boxes)

        matched_idxs: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        matched_gt_boxes: list[torch.Tensor] = []
        matched_attrs: list[torch.Tensor] = []
        matched_has_attrs: list[torch.Tensor] = []

        for img_idx, (props_i, gt_boxes_i, gt_labels_i) in enumerate(
            zip(proposals, gt_boxes, gt_labels)
        ):
            device = props_i.device
            if gt_boxes_i.numel() == 0:
                clamped = torch.zeros(props_i.shape[0], dtype=torch.int64, device=device)
                labels_i = torch.zeros(props_i.shape[0], dtype=torch.int64, device=device)
                gt_b_i = torch.zeros((props_i.shape[0], 4), dtype=torch.float32, device=device)
                attr_i = torch.zeros(
                    (props_i.shape[0], self.num_attributes), dtype=torch.float32, device=device
                )
                has_attr_i = torch.zeros(props_i.shape[0], dtype=torch.bool, device=device)
            else:
                iou = self.box_similarity(gt_boxes_i, props_i)
                m_idx = self.proposal_matcher(iou)
                clamped = m_idx.clamp(min=0)
                labels_i = gt_labels_i[clamped].to(dtype=torch.int64)
                labels_i[m_idx == self.proposal_matcher.BELOW_LOW_THRESHOLD] = 0
                labels_i[m_idx == self.proposal_matcher.BETWEEN_THRESHOLDS] = -1
                gt_b_i = gt_boxes_i[clamped]

                if self.num_attributes > 0 and "attributes" in targets[img_idx]:
                    attr_i = targets[img_idx]["attributes"][clamped]
                    has_attr_i = targets[img_idx]["has_attributes"][clamped]
                    has_attr_i = has_attr_i & (labels_i > 0)
                else:
                    attr_i = torch.zeros(
                        (props_i.shape[0], self.num_attributes), dtype=torch.float32, device=device
                    )
                    has_attr_i = torch.zeros(props_i.shape[0], dtype=torch.bool, device=device)

            matched_idxs.append(clamped)
            labels.append(labels_i)
            matched_gt_boxes.append(gt_b_i)
            matched_attrs.append(attr_i)
            matched_has_attrs.append(has_attr_i)

        sampled_pos_inds, sampled_neg_inds = self.fg_bg_sampler(labels)
        sampled_proposals: list[torch.Tensor] = []
        sampled_labels: list[torch.Tensor] = []
        sampled_reg_targets: list[torch.Tensor] = []
        sampled_attrs: list[torch.Tensor] = []
        sampled_has_attrs: list[torch.Tensor] = []

        for img_idx in range(len(proposals)):
            pos_idx = torch.where(sampled_pos_inds[img_idx])[0]
            neg_idx = torch.where(sampled_neg_inds[img_idx])[0]
            keep = torch.cat([pos_idx, neg_idx], dim=0)

            sampled_proposals.append(proposals[img_idx][keep])
            sampled_labels.append(labels[img_idx][keep])
            sampled_attrs.append(matched_attrs[img_idx][keep])
            sampled_has_attrs.append(matched_has_attrs[img_idx][keep])

            reg_t = self.box_coder.encode_single(
                matched_gt_boxes[img_idx][keep], proposals[img_idx][keep]
            )
            sampled_reg_targets.append(reg_t)

        return (
            sampled_proposals,
            sampled_labels,
            sampled_reg_targets,
            sampled_attrs,
            sampled_has_attrs,
        )

    def _compute_losses(
        self,
        class_logits: torch.Tensor,
        box_regression: torch.Tensor,
        box_features: torch.Tensor,
        labels: list[torch.Tensor],
        regression_targets: list[torch.Tensor],
        attr_targets: list[torch.Tensor],
        has_attrs: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        labels_cat = torch.cat(labels, dim=0)
        reg_targets_cat = torch.cat(regression_targets, dim=0)

        loss_cls = F.cross_entropy(class_logits, labels_cat)

        fg_inds = torch.where(labels_cat > 0)[0]
        if fg_inds.numel() > 0:
            fg_labels = labels_cat[fg_inds]
            box_reg_reshaped = box_regression.reshape(class_logits.shape[0], -1, 4)
            pred_fg_deltas = box_reg_reshaped[fg_inds, fg_labels]
            loss_box = F.smooth_l1_loss(
                pred_fg_deltas,
                reg_targets_cat[fg_inds],
                beta=1.0 / 9.0,
                reduction="sum",
            ) / max(1, labels_cat.numel())
        else:
            loss_box = box_regression.sum() * 0.0

        losses = {"loss_classifier": loss_cls, "loss_box_reg": loss_box}

        if self.num_attributes > 0 and self.attr_score is not None:
            attr_targets_cat = torch.cat(attr_targets, dim=0)
            has_attrs_cat = torch.cat(has_attrs, dim=0)
            attr_inds = torch.where((labels_cat > 0) & has_attrs_cat)[0]
            if attr_inds.numel() > 0:
                attr_logits = self._predict_attributes(
                    box_features[attr_inds], labels_cat[attr_inds]
                )
                loss_attr = F.binary_cross_entropy_with_logits(
                    attr_logits, attr_targets_cat[attr_inds]
                )
                losses["loss_attribute"] = loss_attr * self.attr_loss_weight
            else:
                n_dummy = box_features[:1].shape[0]
                dummy_logits = self._predict_attributes(
                    box_features[:n_dummy],
                    torch.zeros(n_dummy, dtype=torch.int64, device=box_features.device),
                )
                losses["loss_attribute"] = dummy_logits.sum() * 0.0

        return losses

    def _postprocess_detections(
        self,
        class_logits: torch.Tensor,
        box_regression: torch.Tensor,
        box_features: torch.Tensor,
        proposals: list[torch.Tensor],
        image_shapes: list[tuple[int, int]],
        score_thresh: float | None = None,
        min_boxes: int = 0,
        max_boxes: int | None = None,
        return_features: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        device = class_logits.device
        num_classes = class_logits.shape[-1]
        thresh = self.score_thresh if score_thresh is None else float(score_thresh)
        max_det = self.detections_per_img if max_boxes is None else int(max_boxes)

        boxes_per_image = [p.shape[0] for p in proposals]
        pred_boxes = self.box_coder.decode(box_regression, proposals)
        pred_scores = F.softmax(class_logits, dim=-1)

        pred_boxes_list = pred_boxes.split(boxes_per_image, 0)
        pred_scores_list = pred_scores.split(boxes_per_image, 0)
        features_list = box_features.split(boxes_per_image, 0)

        results: list[dict[str, torch.Tensor]] = []
        for boxes, scores, feats, img_shape in zip(
            pred_boxes_list, pred_scores_list, features_list, image_shapes
        ):
            boxes = box_ops.clip_boxes_to_image(boxes, img_shape)
            num_props = boxes.shape[0]
            if num_props == 0:
                empty = {
                    "boxes": torch.zeros((0, 4), device=device),
                    "labels": torch.zeros((0,), dtype=torch.int64, device=device),
                    "scores": torch.zeros((0,), device=device),
                }
                if self.num_attributes > 0:
                    empty["attr_labels"] = torch.zeros((0,), dtype=torch.int64, device=device)
                    empty["attr_scores"] = torch.zeros((0,), device=device)
                if return_features:
                    empty["features"] = torch.zeros((0, feats.shape[1]), device=device)
                results.append(empty)
                continue

            fg_scores = scores[:, 1:]
            best_fg_scores, best_fg_cls = fg_scores.max(dim=1)
            best_labels = best_fg_cls + 1
            best_boxes = boxes[torch.arange(num_props, device=device), best_labels]

            valid_size = box_ops.remove_small_boxes(best_boxes, min_size=1e-2)
            best_boxes = best_boxes[valid_size]
            best_scores = best_fg_scores[valid_size]
            best_labels = best_labels[valid_size]
            best_feats = feats[valid_size]

            keep_nms = box_ops.batched_nms(
                best_boxes, best_scores, best_labels, self.nms_thresh
            )
            nms_boxes = best_boxes[keep_nms]
            nms_scores = best_scores[keep_nms]
            nms_labels = best_labels[keep_nms]
            nms_feats = best_feats[keep_nms]

            above_thresh = torch.where(nms_scores > thresh)[0]
            if min_boxes > 0 and above_thresh.numel() < min_boxes:
                selected = torch.arange(min(min_boxes, nms_scores.numel()), device=device)
            else:
                selected = above_thresh
            selected = selected[:max_det]

            out_boxes = nms_boxes[selected]
            out_scores = nms_scores[selected]
            out_labels = nms_labels[selected]
            out_feats = nms_feats[selected]

            det: dict[str, torch.Tensor] = {
                "boxes": out_boxes,
                "labels": out_labels,
                "scores": out_scores,
            }
            if self.num_attributes > 0 and self.attr_score is not None and out_feats.numel() > 0:
                attr_logits = self._predict_attributes(out_feats, out_labels)
                attr_probs = torch.sigmoid(attr_logits)
                top_attr_scores, top_attr_ids = attr_probs.max(dim=1)
                det["attr_labels"] = top_attr_ids
                det["attr_scores"] = top_attr_scores
            elif self.num_attributes > 0:
                det["attr_labels"] = torch.zeros((0,), dtype=torch.int64, device=device)
                det["attr_scores"] = torch.zeros((0,), device=device)

            if return_features:
                det["features"] = out_feats

            results.append(det)

        return results

    def forward(
        self,
        features: dict[str, torch.Tensor],
        proposals: list[torch.Tensor],
        image_shapes: list[tuple[int, int]],
        targets: list[dict[str, torch.Tensor]] | None = None,
        return_features: bool = False,
        score_thresh: float | None = None,
        min_boxes: int = 0,
        max_boxes: int | None = None,
    ):
        if self.training:
            if targets is None:
                raise ValueError("targets must be provided during training")
            (
                proposals,
                labels,
                regression_targets,
                attr_targets,
                has_attrs,
            ) = self._select_training_samples(proposals, targets)
        else:
            labels = regression_targets = attr_targets = has_attrs = None

        pooled = self.box_roi_pool(features, proposals, image_shapes)
        box_features = self.box_head(pooled)
        class_logits = self.cls_score(box_features)
        box_regression = self.bbox_pred(box_features)

        if self.training:
            losses = self._compute_losses(
                class_logits,
                box_regression,
                box_features,
                labels,
                regression_targets,
                attr_targets,
                has_attrs,
            )
            return [], losses

        detections = self._postprocess_detections(
            class_logits,
            box_regression,
            box_features,
            proposals,
            image_shapes,
            score_thresh=score_thresh,
            min_boxes=min_boxes,
            max_boxes=max_boxes,
            return_features=return_features,
        )
        return detections, {}
