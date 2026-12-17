"""
app.py
======
Backend REST API Flask untuk Website Penerjemah Inggris <-> Indonesia
Mendukung dua mesin (Dual-Engine):
  1. bilstm     -> BiLSTM Encoder-Decoder + Bahdanau Attention (TensorFlow/Keras)
  2. pretrained -> Helsinki-NLP/opus-mt-en-id & opus-mt-id-en (Akurasi Tinggi)

Endpoint:
  GET  /               -> Antarmuka Web Hybrid Light & Dark (static/index.html)
  GET  /api/health     -> Status kesiapan kedua mesin model
  POST /api/translate  -> Body JSON: { "text": "...", "direction": "en-id", "engine": "pretrained" }
"""

from __future__ import annotations

import os
import threading
import webbrowser

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from model_lstm_pipeline import BiLSTMTranslatorService
from pretrained_engine import PretrainedOPUSMTEngine

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

bilstm_service = BiLSTMTranslatorService()
pretrained_service = PretrainedOPUSMTEngine()


@app.route("/")
def serve_index():
    return send_from_directory("static", "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "engines": {
            "bilstm_attention": {
                "loaded": bilstm_service.loaded,
                "note": "Siap digunakan" if bilstm_service.loaded else "Jalankan python model_lstm_pipeline.py untuk melatih bobot lokal."
            },
            "pretrained_opus_mt": {
                "available": True,
                "models": ["Helsinki-NLP/opus-mt-en-id", "Helsinki-NLP/opus-mt-id-en"]
            }
        }
    })


@app.route("/api/translate", methods=["POST"])
def translate():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    direction = str(payload.get("direction", "en-id")).strip().lower()
    engine = str(payload.get("engine", "pretrained")).strip().lower()

    if not text:
        return jsonify({"error": "Teks masukan tidak boleh kosong."}), 400
    if direction not in ("en-id", "id-en"):
        return jsonify({"error": "Arah terjemahan harus 'en-id' atau 'id-en'."}), 400

    try:
        if engine == "bilstm":
            result = bilstm_service.translate(text, direction=direction)
        else:
            result = pretrained_service.translate(text, direction=direction)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    url = "http://127.0.0.1:5050"
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Server Penerjemah EN <-> ID aktif di {url}")
    app.run(host="127.0.0.1", port=5050, debug=True)

