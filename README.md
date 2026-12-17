# Website Penerjemah Inggris ↔ Indonesia (BiLSTM + Bahdanau Attention & Pre-trained OPUS-MT)

Proyek ini mengimplementasikan sistem penerjemahan mesin dua arah (**English ↔ Indonesian**) dengan antarmuka web **Hybrid Light & Dark** yang dinamis, dilengkapi transparansi tahapan pipeline dari awal hingga akhir (preprocessing, tokenisasi, pemetaan ID, encoding, decoding/attention, hingga output akhir).

## Struktur Proyek

```
translator_lstm_en_id/
├── app.py                     # Backend REST API Flask (dual-engine)
├── model_lstm_pipeline.py     # Pipeline lengkap BiLSTM + Bahdanau Attention (Tahap 1–8)
├── pretrained_engine.py       # Mesin akurasi tinggi Helsinki-NLP/opus-mt-en-id & id-en
├── sample_dataset.csv         # Contoh dataset paralel EN–ID
├── requirements.txt           # Dependensi Python
└── static/
    └── index.html             # Antarmuka web Hybrid Light & Dark + Pipeline Visualizer
```

## Cara Menjalankan

1. **Instal dependensi:**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **(Opsional) Latih model BiLSTM lokal:**
   ```bash
   python model_lstm_pipeline.py
   ```
   Untuk akurasi optimal pada mode BiLSTM mandiri, ganti `sample_dataset.csv` dengan korpus paralel yang lebih besar (mis. OPUS/Tatoeba EN–ID).

3. **Jalankan server website:**
   ```bash
   python app.py
   ```
   Buka `http://127.0.0.1:5000` di peramban. Model pre-trained `Helsinki-NLP/opus-mt-en-id` dan `Helsinki-NLP/opus-mt-id-en` akan diunduh otomatis pada penggunaan pertama.

## Referensi Utama
- Hochreiter & Schmidhuber (1997) — Long Short-Term Memory
- Bahdanau et al. (2015) — Neural Machine Translation by Jointly Learning to Align and Translate
- Tiedemann & Thottingal (2020) — OPUS-MT: Building Open Translation Services for the World
- Papineni et al. (2002) — BLEU Evaluation Metric
