"""
Translation Utility — translates alert messages to Indian languages.
Uses Helsinki-NLP opus-mt models (all public, no auth required).
"""
from transformers import MarianMTModel, MarianTokenizer
import torch
from functools import lru_cache

# Helsinki-NLP public opus-mt models for EN -> Indian languages
LANG_MODELS = {
    "hi": "Helsinki-NLP/opus-mt-en-hi",
    "mr": "Helsinki-NLP/opus-mt-en-mr",
    "ta": "Helsinki-NLP/opus-mt-en-ta",
    "te": "Helsinki-NLP/opus-mt-en-te",
    "bn": "Helsinki-NLP/opus-mt-en-bn",
    "gu": "Helsinki-NLP/opus-mt-en-gu",
    "kn": "Helsinki-NLP/opus-mt-en-kn",
    "ml": "Helsinki-NLP/opus-mt-en-ml",
    "or": "Helsinki-NLP/opus-mt-en-or",
    "pa": "Helsinki-NLP/opus-mt-en-pa",
}


class IndicTranslator:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._cache: dict = {}

    def _load(self, lang: str):
        if lang not in self._cache:
            model_name = LANG_MODELS[lang]
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name).to(self.device)
            model.eval()
            self._cache[lang] = (tokenizer, model)
        return self._cache[lang]

    def translate(self, text: str, target_lang: str) -> str:
        """Translate English text to target Indian language."""
        if target_lang not in LANG_MODELS:
            return text
        try:
            tokenizer, model = self._load(target_lang)
            inputs = tokenizer([text], return_tensors="pt", padding=True,
                               truncation=True, max_length=256).to(self.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=256)
            return tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception:
            return text   # fallback to English

    def translate_alert(self, message_en: str, languages: list[str]) -> dict[str, str]:
        """Translate an alert message to multiple languages."""
        result = {"en": message_en}
        for lang in languages:
            result[lang] = self.translate(message_en, lang)
        return result


_translator: IndicTranslator | None = None


def get_translator(device: str = "cpu") -> IndicTranslator:
    global _translator
    if _translator is None:
        _translator = IndicTranslator(device)
    return _translator
