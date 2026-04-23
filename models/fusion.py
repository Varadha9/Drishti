"""
Multimodal Fusion — aligns vision & language embeddings in a joint space.
Uses a lightweight projection + cross-attention head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalFusion(nn.Module):
    def __init__(self, vision_dim: int, lang_dim: int, fusion_dim: int = 512):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, fusion_dim)
        self.lang_proj = nn.Linear(lang_dim, fusion_dim)
        self.cross_attn = nn.MultiheadAttention(fusion_dim, num_heads=8, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Linear(fusion_dim // 2, fusion_dim),
        )

    def forward(
        self,
        vision_emb: torch.Tensor,   # (B, vision_dim)
        lang_emb: torch.Tensor,     # (B, lang_dim)
    ) -> dict[str, torch.Tensor]:
        v = self.vision_proj(vision_emb).unsqueeze(1)   # (B, 1, D)
        l = self.lang_proj(lang_emb).unsqueeze(1)       # (B, 1, D)

        fused, attn_weights = self.cross_attn(query=l, key=v, value=v)
        fused = fused.squeeze(1)                        # (B, D)
        output = self.classifier(fused)

        # Cosine similarity score (query–image relevance)
        similarity = F.cosine_similarity(
            F.normalize(v.squeeze(1), dim=-1),
            F.normalize(l.squeeze(1), dim=-1),
        )
        return {"embedding": output, "similarity": similarity, "attn": attn_weights}


class DrishtiModel(nn.Module):
    """End-to-end Drishti multimodal model."""
    def __init__(self, vision_dim: int = 512, lang_dim: int = 768, fusion_dim: int = 512):
        super().__init__()
        self.fusion = MultimodalFusion(vision_dim, lang_dim, fusion_dim)
        # Disaster classification head
        self.disaster_head = nn.Linear(fusion_dim, 5)   # flood, drought, cyclone, fire, normal
        # Severity regression head
        self.severity_head = nn.Linear(fusion_dim, 1)

    def forward(self, vision_emb: torch.Tensor, lang_emb: torch.Tensor) -> dict:
        out = self.fusion(vision_emb, lang_emb)
        emb = out["embedding"]
        return {
            **out,
            "disaster_logits": self.disaster_head(emb),
            "severity": torch.sigmoid(self.severity_head(emb)).squeeze(-1),
        }


DISASTER_LABELS = ["flood", "drought", "cyclone", "fire", "normal"]
