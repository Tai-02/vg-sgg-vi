import torch
from torch import nn


class SceneGraphTransformer(nn.Module):
    def __init__(
        self,
        num_objects: int,
        num_predicates: int,
        visual_dim: int = 2048,
        hidden: int = 256,
        heads: int = 4,
        layers: int = 3,
        dropout: float = 0.2,
        use_transformer: bool = True,
        use_visual: bool = True,
        use_spatial: bool = True,
        use_semantic: bool = True,
    ) -> None:
        super().__init__()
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
        self.obj_emb = nn.Embedding(num_objects + 1, hidden, padding_idx=0)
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
        self.type_emb = nn.Embedding(6, hidden)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_predicates + 1),
        )

    def forward(
        self,
        visual: torch.Tensor,
        spatial: torch.Tensor,
        subject: torch.Tensor,
        object: torch.Tensor,
    ) -> torch.Tensor:
        b = visual.size(0)
        if self.use_visual:
            vf = self.visual_proj(visual)
        else:
            vf = torch.zeros((b, 3, self.hidden), device=visual.device, dtype=visual.dtype)

        if self.use_semantic:
            se = self.obj_emb(subject)
            oe = self.obj_emb(object)
            semantic = self.semantic_proj(torch.cat([se, oe], dim=-1)).unsqueeze(1)
        else:
            semantic = torch.zeros((b, 1, self.hidden), device=visual.device, dtype=visual.dtype)

        if self.use_spatial:
            spatial_tok = self.spatial_proj(spatial).unsqueeze(1)
        else:
            spatial_tok = torch.zeros((b, 1, self.hidden), device=visual.device, dtype=visual.dtype)

        rel_tok = self.rel_token.expand(b, -1, -1)
        tokens = torch.cat([rel_tok, vf, spatial_tok, semantic], dim=1)
        type_ids = torch.arange(6, device=tokens.device).unsqueeze(0)
        tokens = tokens + self.type_emb(type_ids)

        if self.use_transformer:
            tokens = self.transformer(tokens)

        cls_out = self.norm(tokens[:, 0])
        mean_out = self.norm(tokens[:, 1:].mean(dim=1))
        fused = torch.cat([cls_out, mean_out], dim=-1)
        return self.classifier(fused)
