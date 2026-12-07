import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

class RelationTransformer(nn.Module):
    def __init__(self,
        num_objects,
        num_predicates,
        hidden=256,
        heads=4,
        layers=2,
        dropout=0.2,
        freeze_backbone=True,
        use_transformer=True,
        use_visual=True,
        use_spatial=True,
        use_semantic=True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.cnn.parameters():
                p.requires_grad = False
        self.visual_proj = nn.Linear(512, hidden)
        self.obj_emb = nn.Embedding(num_objects + 1, hidden, padding_idx=0)
        self.spatial_proj = nn.Sequential(nn.Linear(12,
            hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden,
            hidden))
        self.semantic_proj = nn.Sequential(nn.Linear(hidden * 2,
            hidden),
            nn.ReLU(),
            nn.Dropout(dropout))
        self.type_emb = nn.Embedding(5, hidden)
        enc = nn.TransformerEncoderLayer(d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu')
        self.transformer = nn.TransformerEncoder(enc,
            num_layers=layers,
            enable_nested_tensor=False)
        self.use_transformer = use_transformer
        self.use_visual = use_visual
        self.use_spatial = use_spatial
        self.use_semantic = use_semantic
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(nn.Linear(hidden,
            hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden,
            num_predicates + 1))

    def forward(self, visual, spatial, subject, object):
        b = visual.size(0)
        if self.use_visual:
            x = visual.reshape(b * 3, *visual.shape[2:])
            if self.freeze_backbone:
                self.cnn.eval()
                with torch.no_grad():
                    vf = self.cnn(x).flatten(1)
            else:
                vf = self.cnn(x).flatten(1)
            vf = self.visual_proj(vf).reshape(b, 3, -1)
        else:
            vf = torch.zeros((b,
                3,
                self.visual_proj.out_features),
                device=visual.device,
                dtype=visual.dtype)
        se = self.obj_emb(subject)
        oe = self.obj_emb(object)
        semantic = self.semantic_proj(torch.cat([se, oe], dim=-1)).unsqueeze(1)
        if not self.use_semantic:
            semantic = torch.zeros_like(semantic)
        spatial_token = self.spatial_proj(spatial).unsqueeze(1)
        if not self.use_spatial:
            spatial_token = torch.zeros_like(spatial_token)
        tokens = torch.cat([vf, spatial_token, semantic], dim=1)
        tokens = tokens + self.type_emb(torch.arange(5, device=tokens.device)).unsqueeze(0)
        if self.use_transformer:
            tokens = self.transformer(tokens)
        fused = self.norm(tokens.mean(dim=1))
        return self.classifier(fused)
