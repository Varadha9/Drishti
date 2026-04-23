"""
Language Encoder — multilingual query encoder using AI4Bharat IndicBERT.
Supports 10 Indian languages + English.
"""
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from langdetect import detect


SUPPORTED_LANGS = {"en", "hi", "mr", "ta", "te", "bn", "gu", "kn", "ml", "or"}
# MuRIL: publicly available multilingual model trained on 17 Indian languages
INDIC_MODEL = "google/muril-base-cased"


class IndicLanguageEncoder(nn.Module):
    def __init__(self, model_name: str = INDIC_MODEL, max_length: int = 128):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        self.embed_dim = self.model.config.hidden_size

    def detect_language(self, text: str) -> str:
        try:
            lang = detect(text)
            return lang if lang in SUPPORTED_LANGS else "en"
        except Exception:
            return "en"

    @torch.no_grad()
    def encode(self, queries: list[str], device: str = "cpu") -> torch.Tensor:
        """Returns (N, embed_dim) CLS-token embeddings."""
        enc = self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        out = self.model(**enc)
        return out.last_hidden_state[:, 0, :].float()   # CLS token

    def forward(self, queries: list[str], device: str = "cpu") -> torch.Tensor:
        return self.encode(queries, device)
