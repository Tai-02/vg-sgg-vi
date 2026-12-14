from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead, RegionProposalNetwork
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import MultiScaleRoIAlign

from .backbone import ResNet101C4Backbone
from .roi_heads import VGRoIHeads


class FasterRCNNVG(nn.Module):

    def __init__(
        self,
        num_objects: int = 1600,
        num_attributes: int = 400,
        pretrained_backbone: bool = True,
        backbone_weights_path: str | None = None,
        trainable_backbone_layers: int = 3,
        freeze_bn: bool = True,
        allow_uncalibrated_frozen_bn: bool = False,
        min_size: int = 600,
        max_size: int = 1000,
        anchor_sizes: tuple[int, ...] = (64, 128, 256, 512),
        aspect_ratios: tuple[float, ...] = (0.5, 1.0, 2.0),
        rpn_pre_nms_top_n_train: int = 12000,
        rpn_pre_nms_top_n_test: int = 6000,
        rpn_post_nms_top_n_train: int = 2000,
        rpn_post_nms_top_n_test: int = 300,
        rpn_nms_thresh: float = 0.7,
        box_batch_size_per_image: int = 256,
        box_positive_fraction: float = 0.25,
        box_score_thresh: float = 0.05,
        box_nms_thresh: float = 0.5,
        box_detections_per_img: int = 100,
        attr_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_objects = int(num_objects)
        self.num_classes = self.num_objects + 1
        self.num_attributes = int(num_attributes)

        self.transform = GeneralizedRCNNTransform(
            min_size=min_size,
            max_size=max_size,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
        )

        self.backbone = ResNet101C4Backbone(
            pretrained=pretrained_backbone,
            trainable_layers=trainable_backbone_layers,
            freeze_bn=freeze_bn,
            weights_path=backbone_weights_path,
            allow_uncalibrated_frozen_bn=allow_uncalibrated_frozen_bn,
        )

        anchor_generator = AnchorGenerator(
            sizes=(tuple(anchor_sizes),),
            aspect_ratios=(tuple(aspect_ratios),),
        )
        rpn_head = RPNHead(
            self.backbone.out_channels,
            anchor_generator.num_anchors_per_location()[0],
        )
        self.rpn = RegionProposalNetwork(
            anchor_generator=anchor_generator,
            head=rpn_head,
            fg_iou_thresh=0.7,
            bg_iou_thresh=0.3,
            batch_size_per_image=256,
            positive_fraction=0.5,
            pre_nms_top_n={"training": rpn_pre_nms_top_n_train, "testing": rpn_pre_nms_top_n_test},
            post_nms_top_n={
                "training": rpn_post_nms_top_n_train,
                "testing": rpn_post_nms_top_n_test,
            },
            nms_thresh=rpn_nms_thresh,
        )

        box_roi_pool = MultiScaleRoIAlign(
            featmap_names=["0"],
            output_size=14,
            sampling_ratio=2,
        )
        self.roi_heads = VGRoIHeads(
            box_roi_pool=box_roi_pool,
            box_head=self.backbone.box_head,
            num_classes=self.num_classes,
            num_attributes=self.num_attributes,
            batch_size_per_image=box_batch_size_per_image,
            positive_fraction=box_positive_fraction,
            score_thresh=box_score_thresh,
            nms_thresh=box_nms_thresh,
            detections_per_img=box_detections_per_img,
            attr_loss_weight=attr_loss_weight,
        )

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ):
        original_image_sizes = [(img.shape[-2], img.shape[-1]) for img in images]
        images_list, targets = self.transform(images, targets)
        features = self.backbone(images_list.tensors)
        proposals, proposal_losses = self.rpn(images_list, features, targets)
        detections, detector_losses = self.roi_heads(
            features, proposals, images_list.image_sizes, targets
        )

        if self.training:
            losses = {}
            losses.update(proposal_losses)
            losses.update(detector_losses)
            return losses

        detections = self.transform.postprocess(
            detections, images_list.image_sizes, original_image_sizes
        )
        return detections

    @torch.inference_mode()
    def extract_features(
        self,
        images: list[torch.Tensor],
        conf_thresh: float = 0.2,
        min_boxes: int = 10,
        max_boxes: int = 100,
    ) -> list[dict[str, torch.Tensor]]:
        was_training = self.training
        self.eval()
        original_image_sizes = [(img.shape[-2], img.shape[-1]) for img in images]
        images_list, _ = self.transform(images, None)
        features = self.backbone(images_list.tensors)
        proposals, _ = self.rpn(images_list, features, None)
        detections, _ = self.roi_heads(
            features,
            proposals,
            images_list.image_sizes,
            targets=None,
            return_features=True,
            score_thresh=conf_thresh,
            min_boxes=min_boxes,
            max_boxes=max_boxes,
        )
        detections = self.transform.postprocess(
            detections, images_list.image_sizes, original_image_sizes
        )
        if was_training:
            self.train()
        return detections


def build_detector(
    cfg: dict[str, Any],
    num_objects: int,
    num_attributes: int,
    allow_uncalibrated_frozen_bn: bool = False,
) -> FasterRCNNVG:
    model_cfg = cfg.get("model", {})
    return FasterRCNNVG(
        num_objects=num_objects,
        num_attributes=num_attributes,
        pretrained_backbone=bool(model_cfg.get("pretrained_backbone", True)),
        backbone_weights_path=model_cfg.get("backbone_weights_path"),
        trainable_backbone_layers=int(model_cfg.get("trainable_backbone_layers", 3)),
        freeze_bn=bool(model_cfg.get("freeze_bn", True)),
        allow_uncalibrated_frozen_bn=allow_uncalibrated_frozen_bn,
        min_size=int(model_cfg.get("min_size", 600)),
        max_size=int(model_cfg.get("max_size", 1000)),
        anchor_sizes=tuple(model_cfg.get("anchor_sizes", [64, 128, 256, 512])),
        aspect_ratios=tuple(model_cfg.get("aspect_ratios", [0.5, 1.0, 2.0])),
        rpn_pre_nms_top_n_train=int(model_cfg.get("rpn_pre_nms_top_n_train", 12000)),
        rpn_pre_nms_top_n_test=int(model_cfg.get("rpn_pre_nms_top_n_test", 6000)),
        rpn_post_nms_top_n_train=int(model_cfg.get("rpn_post_nms_top_n_train", 2000)),
        rpn_post_nms_top_n_test=int(model_cfg.get("rpn_post_nms_top_n_test", 300)),
        rpn_nms_thresh=float(model_cfg.get("rpn_nms_thresh", 0.7)),
        box_batch_size_per_image=int(model_cfg.get("box_batch_size_per_image", 256)),
        box_positive_fraction=float(model_cfg.get("box_positive_fraction", 0.25)),
        box_score_thresh=float(model_cfg.get("box_score_thresh", 0.05)),
        box_nms_thresh=float(model_cfg.get("box_nms_thresh", 0.5)),
        box_detections_per_img=int(model_cfg.get("box_detections_per_img", 100)),
        attr_loss_weight=float(model_cfg.get("attr_loss_weight", 0.5)),
    )


def load_detector_checkpoint(
    checkpoint_path: str | Path,
    config_fallback: dict[str, Any] | None = None,
    vocab_fallback: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[FasterRCNNVG, dict[str, Any], dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"]
    ckpt_cfg = deepcopy(ckpt.get("cfg") or config_fallback or {})
    vocab = ckpt.get("vocab") or vocab_fallback
    if vocab is None:
        raise ValueError(
            f"Checkpoint {checkpoint_path} has no 'vocab' entry and no fallback vocab was provided."
        )

    num_objects = len(vocab["objects"]) - 1
    num_attributes = len(vocab["attributes"])
    uses_batchnorm = any(k.endswith("num_batches_tracked") for k in state_dict)

    model_cfg = ckpt_cfg.setdefault("model", {})
    model_cfg["pretrained_backbone"] = False
    model_cfg["backbone_weights_path"] = None
    model_cfg["freeze_bn"] = not uses_batchnorm

    model = build_detector(
        ckpt_cfg,
        num_objects=num_objects,
        num_attributes=num_attributes,
        allow_uncalibrated_frozen_bn=not uses_batchnorm,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, vocab, ckpt_cfg, ckpt
