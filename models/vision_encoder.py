"""
Vision Encoder — wraps OpenCLIP ViT to produce EO image embeddings.
Supports optical, SAR, multispectral tiles.
"""
import torch
import torch.nn as nn
import open_clip
import numpy as np
from PIL import Image


class EOVisionEncoder(nn.Module):
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        super().__init__()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval()
        self.embed_dim = self.model.visual.output_dim

    @torch.no_grad()
    def encode(self, images: list[np.ndarray], device: str = "cpu") -> torch.Tensor:
        """
        images: list of HxWxC uint8 numpy arrays (RGB or grayscale→RGB)
        returns: (N, embed_dim) float32 tensor
        """
        tensors = []
        for img in images:
            if img.ndim == 2:                          # grayscale SAR
                img = np.stack([img] * 3, axis=-1)
            elif img.shape[0] in (1, 2, 4):            # CHW → HWC, pick first 3
                img = np.moveaxis(img[:3], 0, -1)
            pil = Image.fromarray(img.astype(np.uint8))
            tensors.append(self.preprocess(pil))
        batch = torch.stack(tensors).to(device)
        return self.model.encode_image(batch).float()

    def forward(self, images: list[np.ndarray], device: str = "cpu") -> torch.Tensor:
        return self.encode(images, device)
