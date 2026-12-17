"""
pretrained_engine.py
====================
Mesin Terjemahan Pre-trained Akurasi Tinggi Menggunakan OPUS-MT (MarianMT)
dari Helsinki-NLP di Hugging Face:
  - EN -> ID : Helsinki-NLP/opus-mt-en-id
  - ID -> EN : Helsinki-NLP/opus-mt-id-en

Referensi:
  Tiedemann, J., & Thottingal, S. (2020). OPUS-MT – Building open translation
  services for the World. EAMT 2020. https://aclanthology.org/2020.eamt-1.61/
"""

from __future__ import annotations

import time
from typing import Any, Dict

try:
    from transformers import MarianMTModel, MarianTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


MODEL_MAP = {
    "en-id": "Helsinki-NLP/opus-mt-en-id",
    "id-en": "Helsinki-NLP/opus-mt-id-en",
}


class PretrainedOPUSMTEngine:
    """Lazy-loading wrapper untuk model pre-trained EN<->ID OPUS-MT."""

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def _get_model(self, direction: str):
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "Library transformers/torch belum terpasang. Jalankan: pip install -r requirements.txt"
            )
        if direction not in MODEL_MAP:
            raise ValueError(f"Arah tidak valid: {direction}. Gunakan 'en-id' atau 'id-en'.")

        if direction not in self._cache:
            model_name = MODEL_MAP[direction]
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)
            model.eval()
            self._cache[direction] = (tokenizer, model, model_name)
        return self._cache[direction]

    def translate(self, text: str, direction: str = "en-id", num_beams: int = 4) -> Dict[str, Any]:
        """Menjalankan terjemahan akurat dengan beam search dan trace tahapan."""
        t0 = time.perf_counter()
        cleaned = text.strip()
        tokenizer, model, model_name = self._get_model(direction)

        # Tahap 1: Tokenisasi subword SentencePiece
        encoded = tokenizer([cleaned], return_tensors="pt", padding=True, truncation=True, max_length=256)
        input_ids = encoded["input_ids"][0].tolist()
        subwords = tokenizer.convert_ids_to_tokens(input_ids)

        # Tahap 2: Generasi autoregresif dengan Beam Search
        generated = model.generate(
            **encoded,
            num_beams=num_beams,
            max_new_tokens=256,
            early_stopping=True,
        )
        out_ids = generated[0].tolist()
        out_subwords = tokenizer.convert_ids_to_tokens(out_ids)

        # Tahap 3: Detokenisasi ke kalimat akhir
        translation = tokenizer.decode(generated[0], skip_special_tokens=True)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "engine": f"Pre-trained OPUS-MT ({model_name})",
            "direction": direction,
            "translation": translation,
            "latency_ms": latency_ms,
            "stages": [
                {"step": 1, "name": "Normalisasi Input", "detail": cleaned},
                {"step": 2, "name": "Tokenisasi Subword (SentencePiece)", "detail": subwords},
                {"step": 3, "name": "Pemetaan ID Token Sumber", "detail": input_ids},
                {"step": 4, "name": "Encoder–Decoder Pre-trained (Beam Search)", "detail": f"Model {model_name}, num_beams={num_beams}"},
                {"step": 5, "name": "Token Subword Target", "detail": out_subwords},
                {"step": 6, "name": "Detokenisasi & Output Akhir", "detail": translation},
            ],
        }
