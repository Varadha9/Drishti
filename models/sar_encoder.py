"""
SAR Encoder — Swin Transformer backbone for Sentinel-1 SAR imagery.
Handles VV/VH dual-polarization input, outputs 512-dim embeddings.
"""
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import timm


class SAREncoder(nn.Module):
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        # Swin-T pretrained on ImageNet, adapted for SAR
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=0,          # remove classifier head
            in_chans=3,             # VV, VH, VV-VH ratio → 3 channels
        )
        backbone_dim = self.backbone.num_features
        self.proj = nn.Linear(backbone_dim, embed_dim)
        self.embed_dim = embed_dim

    def preprocess_sar(self, vv: np.ndarray, vh: np.ndarray) -> np.ndarray:
        """
        Convert VV/VH SAR bands to 3-channel uint8 image.
        Channels: [VV_norm, VH_norm, VV-VH ratio]
        """
        def norm(x):
            x = np.clip(x, np.percentile(x, 2), np.percentile(x, 98))
            return ((x - x.min()) / (x.max() - x.min() + 1e-8) * 255).astype(np.uint8)

        vv_n = norm(vv)
        vh_n = norm(vh)
        ratio = norm(vv.astype(np.float32) - vh.astype(np.float32))
        return np.stack([vv_n, vh_n, ratio], axis=-1)   # HxWx3

    @torch.no_grad()
    def encode(self, sar_pairs: list[tuple[np.ndarray, np.ndarray]], device: str = "cpu") -> torch.Tensor:
        """
        sar_pairs: list of (vv_band, vh_band) numpy arrays
        returns: (N, embed_dim) tensor
        """
        import torchvision.transforms as T
        transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensors = []
        for vv, vh in sar_pairs:
            rgb = self.preprocess_sar(vv, vh)
            tensors.append(transform(Image.fromarray(rgb)))
        batch = torch.stack(tensors).to(device)
        feats = self.backbone(batch)
        return self.proj(feats).float()

    def forward(self, sar_pairs: list[tuple], device: str = "cpu") -> torch.Tensor:
        return self.encode(sar_pairs, device)
