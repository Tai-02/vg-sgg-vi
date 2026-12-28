import torch
from torch import nn


def compute_pair_spatial_batch(s_boxes: torch.Tensor, o_boxes: torch.Tensor) -> torch.Tensor:
    sx1, sy1, sx2, sy2 = s_boxes.unbind(dim=-1)
    ox1, oy1, ox2, oy2 = o_boxes.unbind(dim=-1)

    sw = (sx2 - sx1).clamp(min=1e-4)
    sh = (sy2 - sy1).clamp(min=1e-4)
    ow = (ox2 - ox1).clamp(min=1e-4)
    oh = (oy2 - oy1).clamp(min=1e-4)

    scx = 0.5 * (sx1 + sx2)
    scy = 0.5 * (sy1 + sy2)
    ocx = 0.5 * (ox1 + ox2)
    ocy = 0.5 * (oy1 + oy2)

    ix1 = torch.maximum(sx1, ox1)
    iy1 = torch.maximum(sy1, oy1)
    ix2 = torch.minimum(sx2, ox2)
    iy2 = torch.minimum(sy2, oy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    area_s = (sw * sh).clamp(min=1e-6)
    area_o = (ow * oh).clamp(min=1e-6)
    union = (area_s + area_o - inter).clamp(min=1e-6)
    iou = inter / union
    area_ratio = (area_s / area_o).clamp(max=100.0)

    return torch.stack(
        [sx1, sy1, sw, sh, ox1, oy1, ow, oh, ocx - scx, ocy - scy, area_ratio, iou],
        dim=-1,
    )


class SceneContextGraphTransformer(nn.Module):
    def __init__(
        self,
        num_objects: int,
        num_predicates: int,
        visual_dim: int = 2048,
        hidden: int = 256,
        obj_layers: int = 2,
        rel_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.2,
        use_transformer: bool = True,
        use_visual: bool = True,
        use_spatial: bool = True,
        use_semantic: bool = True,
    ) -> None:
        super().__init__()
        self.num_objects = int(num_objects)
        self.num_predicates = int(num_predicates)
        self.hidden = int(hidden)
        self.use_transformer = bool(use_transformer)
        self.use_visual = bool(use_visual)
        self.use_spatial = bool(use_spatial)
        self.use_semantic = bool(use_semantic)

        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.box_proj = nn.Sequential(
            nn.Linear(6, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_norm = nn.LayerNorm(hidden)

        obj_enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.obj_transformer = nn.TransformerEncoder(
            obj_enc_layer,
            num_layers=max(1, int(obj_layers)),
            enable_nested_tensor=False,
        )
        self.obj_classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.num_objects + 1),
        )
        self.obj_emb = nn.Embedding(self.num_objects + 1, hidden)

        self.interact_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(12, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.semantic_proj = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.rel_token = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.normal_(self.rel_token, std=0.02)
        self.rel_type_emb = nn.Embedding(6, hidden)

        rel_enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.rel_transformer = nn.TransformerEncoder(
            rel_enc_layer,
            num_layers=max(1, int(rel_layers)),
            enable_nested_tensor=False,
        )
        self.rel_norm = nn.LayerNorm(hidden)
        self.rel_classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.num_predicates + 1),
        )

    def encode_objects(
        self,
        obj_visual: torch.Tensor,
        obj_boxes: torch.Tensor,
        obj_mask: torch.Tensor,
        det_scores: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = obj_visual.shape
        if det_scores is None:
            det_scores = torch.ones((b, n, 1), device=obj_visual.device, dtype=obj_visual.dtype)
        else:
            det_scores = det_scores.unsqueeze(-1) if det_scores.dim() == 2 else det_scores

        areas = (
            (obj_boxes[..., 2] - obj_boxes[..., 0]).clamp(min=0.0)
            * (obj_boxes[..., 3] - obj_boxes[..., 1]).clamp(min=0.0)
        ).unsqueeze(-1)
        geom_in = torch.cat([obj_boxes, areas, det_scores], dim=-1)

        if self.use_visual:
            vis = self.visual_proj(obj_visual)
        else:
            vis = torch.zeros((b, n, self.hidden), device=obj_visual.device, dtype=obj_visual.dtype)

        if self.use_spatial:
            geom = self.box_proj(geom_in)
        else:
            geom = torch.zeros((b, n, self.hidden), device=obj_visual.device, dtype=obj_visual.dtype)

        node_tokens = self.node_norm(vis + geom)
        if self.use_transformer:
            ctx_nodes = self.obj_transformer(node_tokens, src_key_padding_mask=~obj_mask)
        else:
            ctx_nodes = node_tokens

        obj_logits = self.obj_classifier(ctx_nodes)
        obj_probs = torch.softmax(obj_logits.float(), dim=-1).to(self.obj_emb.weight.dtype)
        soft_sem = torch.matmul(obj_probs, self.obj_emb.weight)
        return ctx_nodes, obj_logits, soft_sem

    def predict_relations(
        self,
        ctx_nodes: torch.Tensor,
        soft_sem: torch.Tensor,
        obj_boxes: torch.Tensor,
        pair_batch_idx: torch.Tensor,
        pair_subj_idx: torch.Tensor,
        pair_obj_idx: torch.Tensor,
    ) -> torch.Tensor:
        p = pair_batch_idx.numel()
        if p == 0:
            return torch.zeros(
                (0, self.num_predicates + 1), device=ctx_nodes.device, dtype=ctx_nodes.dtype
            )

        s_ctx = ctx_nodes[pair_batch_idx, pair_subj_idx]
        o_ctx = ctx_nodes[pair_batch_idx, pair_obj_idx]
        interact = self.interact_proj(s_ctx * o_ctx)

        if self.use_spatial:
            spatial_12d = compute_pair_spatial_batch(
                obj_boxes[pair_batch_idx, pair_subj_idx],
                obj_boxes[pair_batch_idx, pair_obj_idx],
            )
            spatial_tok = self.spatial_proj(spatial_12d)
        else:
            spatial_tok = torch.zeros_like(s_ctx)

        if self.use_semantic:
            sem_in = torch.cat(
                [soft_sem[pair_batch_idx, pair_subj_idx], soft_sem[pair_batch_idx, pair_obj_idx]],
                dim=-1,
            )
            sem_tok = self.semantic_proj(sem_in)
        else:
            sem_tok = torch.zeros_like(s_ctx)

        rel_tok = self.rel_token.squeeze(1).expand(p, -1)
        tokens = torch.stack([rel_tok, s_ctx, o_ctx, interact, spatial_tok, sem_tok], dim=1)
        tokens = tokens + self.rel_type_emb(torch.arange(6, device=tokens.device)).unsqueeze(0)

        if self.use_transformer:
            tokens = self.rel_transformer(tokens)

        cls_out = self.rel_norm(tokens[:, 0])
        mean_out = self.rel_norm(tokens[:, 1:].mean(dim=1))
        return self.rel_classifier(torch.cat([cls_out, mean_out], dim=-1))

    def forward(
        self,
        obj_visual: torch.Tensor,
        obj_boxes: torch.Tensor,
        obj_mask: torch.Tensor,
        det_scores: torch.Tensor | None,
        pair_batch_idx: torch.Tensor,
        pair_subj_idx: torch.Tensor,
        pair_obj_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx_nodes, obj_logits, soft_sem = self.encode_objects(
            obj_visual, obj_boxes, obj_mask, det_scores
        )
        rel_logits = self.predict_relations(
            ctx_nodes, soft_sem, obj_boxes, pair_batch_idx, pair_subj_idx, pair_obj_idx
        )
        return obj_logits, rel_logits


SceneGraphTransformer = SceneContextGraphTransformer
