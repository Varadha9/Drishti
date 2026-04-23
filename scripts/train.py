"""
Training script — fine-tunes DrishtiModel on labeled EO + query pairs.
Usage: python scripts/train.py --data_dir data/labeled --epochs 10
"""
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
import numpy as np
from PIL import Image

from models.vision_encoder import EOVisionEncoder
from models.language_encoder import IndicLanguageEncoder
from models.fusion import DrishtiModel, DISASTER_LABELS


class EODataset(Dataset):
    """
    Expects data_dir with:
      annotations.json  →  list of {image, query, label, severity}
      images/           →  image files
    """
    def __init__(self, data_dir: str):
        self.root = Path(data_dir)
        with open(self.root / "annotations.json") as f:
            self.samples = json.load(f)
        self.label_map = {l: i for i, l in enumerate(DISASTER_LABELS)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = np.array(Image.open(self.root / "images" / s["image"]).convert("RGB"))
        return img, s["query"], self.label_map[s["label"]], float(s["severity"])


def collate(batch):
    imgs, queries, labels, severities = zip(*batch)
    return list(imgs), list(queries), torch.tensor(labels), torch.tensor(severities, dtype=torch.float32)


def train(data_dir: str, epochs: int = 10, lr: float = 1e-4, device: str = "cpu"):
    vision_enc = EOVisionEncoder().to(device)
    lang_enc = IndicLanguageEncoder().to(device)
    model = DrishtiModel().to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    cls_loss_fn = nn.CrossEntropyLoss()
    reg_loss_fn = nn.MSELoss()

    loader = DataLoader(EODataset(data_dir), batch_size=8, shuffle=True, collate_fn=collate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, queries, labels, severities in loader:
            labels, severities = labels.to(device), severities.to(device)

            with torch.no_grad():
                v_emb = vision_enc.encode(imgs, device)
                l_emb = lang_enc.encode(queries, device)

            out = model(v_emb, l_emb)
            loss = cls_loss_fn(out["disaster_logits"], labels) + reg_loss_fn(out["severity"], severities)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "drishti_fusion.pt")
    print("Model saved -> drishti_fusion.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/labeled")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.lr, args.device)
