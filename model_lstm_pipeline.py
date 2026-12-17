"""
model_lstm_pipeline.py
======================
Pipeline Lengkap Penerjemahan Mesin Inggris <-> Indonesia Menggunakan
Arsitektur Bidirectional LSTM Encoder-Decoder + Bahdanau Attention.

Setiap tahapan dari awal hingga akhir (Tahap 1 s.d. Tahap 8) ditulis secara
eksplisit dan menghasilkan jejak (trace) terstruktur agar mudah dipelajari,
diuji, dan ditampilkan di antarmuka website.

Catatan Akademik:
- Menggunakan TensorFlow / Keras (Abadi et al., 2016; Chollet, 2015)
- Arsitektur Encoder: Embedding + Bidirectional LSTM (Hochreiter & Schmidhuber, 1997)
- Mekanisme Alignment: Additive / Bahdanau Attention (Bahdanau et al., 2015)
- Evaluasi Otomatis: BLEU Score (Papineni et al., 2002)
"""

from __future__ import annotations

import json
import os
import pickle
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Impor TensorFlow dilakukan secara aman agar modul tetap bisa dibaca/diinspeksi
# pada lingkungan tanpa GPU atau saat pengujian antarmuka saja.
try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


# ==============================================================================
# KONFIGURASI HIPERPARAMETER MODEL (Sesuai Tabel 3 pada Paper)
# ==============================================================================
@dataclass
class LSTMConfig:
    vocab_size: int = 5000          # Ukuran maksimum kosakata (termasuk token khusus)
    embedding_dim: int = 256        # Dimensi vektor embedding
    hidden_units: int = 256         # Unit LSTM per arah (BiLSTM encoder = 512)
    attention_dim: int = 256        # Dimensi ruang proyeksi Bahdanau Attention
    max_input_len: int = 20         # Panjang maksimum kalimat sumber (token)
    max_target_len: int = 22        # Panjang maksimum kalimat target (+ <start>, <end>)
    dropout_rate: float = 0.25      # Regularisasi dropout mencegah overfitting
    learning_rate: float = 1e-3     # Laju belajar optimizer Adam
    batch_size: int = 64
    epochs: int = 40
    val_split: float = 0.15
    test_split: float = 0.10


SPECIAL_TOKENS = {
    "PAD": "<pad>",
    "UNK": "<unk>",
    "START": "<start>",
    "END": "<end>",
    "TO_ID": "<2id>",   # Penanda arah: Inggris -> Indonesia
    "TO_EN": "<2en>",   # Penanda arah: Indonesia -> Inggris
}


# ==============================================================================
# TAHAP 1: PEMBERSIHAN DAN NORMALISASI TEKS
# ==============================================================================
def clean_text(text: str) -> str:
    """
    Normalisasi teks: lowercase, hapus karakter ilegal, beri spasi di sekitar
    tanda baca umum agar tokenisasi kata konsisten.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Beri spasi pada tanda baca utama agar terpisah sebagai token
    text = re.sub(r"([?.!,;:\"\(\)])", r" \1 ", text)
    # Sisakan huruf latin, angka, tanda baca dasar, dan apostrof
    text = re.sub(r"[^a-z0-9?.!,;:'\s-]", "", text)
    # Rapikan spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==============================================================================
# TAHAP 2: PEMUATAN DATASET & EKSPANSI DUA ARAH DENGAN PENANDA ARAH
# ==============================================================================
def load_and_prepare_dataset(csv_path: str) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """
    Membaca dataset paralel CSV (kolom: 'english', 'indonesia'), membersihkan
    baris kosong/duplikat, lalu membuat pasangan dua arah menggunakan token
    penanda arah (<2id> dan <2en>) sehingga satu model tidak bingung arah.
    """
    df = pd.read_csv(csv_path)
    raw_rows = len(df)
    df = df.dropna(subset=["english", "indonesia"]).drop_duplicates()

    df["en_clean"] = df["english"].apply(clean_text)
    df["id_clean"] = df["indonesia"].apply(clean_text)
    df = df[(df["en_clean"].str.len() > 0) & (df["id_clean"].str.len() > 0)]

    src_texts: List[str] = []
    tgt_texts: List[str] = []

    for _, row in df.iterrows():
        en_sent = row["en_clean"]
        id_sent = row["id_clean"]

        # Arah 1: Inggris -> Indonesia
        src_texts.append(f"{SPECIAL_TOKENS['TO_ID']} {en_sent}")
        tgt_texts.append(f"{SPECIAL_TOKENS['START']} {id_sent} {SPECIAL_TOKENS['END']}")

        # Arah 2: Indonesia -> Inggris
        src_texts.append(f"{SPECIAL_TOKENS['TO_EN']} {id_sent}")
        tgt_texts.append(f"{SPECIAL_TOKENS['START']} {en_sent} {SPECIAL_TOKENS['END']}")

    stats = {
        "raw_pairs": raw_rows,
        "clean_unique_pairs": len(df),
        "bidirectional_pairs": len(src_texts),
        "avg_en_words": round(float(df["en_clean"].str.split().str.len().mean()), 2),
        "avg_id_words": round(float(df["id_clean"].str.split().str.len().mean()), 2),
    }
    return src_texts, tgt_texts, stats


# ==============================================================================
# TAHAP 3: TOKENISASI & PADDING SEKUENS
# ==============================================================================
def build_tokenizer(texts: List[str], vocab_size: int) -> Any:
    """Membangun tokenizer gabungan EN+ID dengan filter kosong agar token khusus aman."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow belum terpasang. Jalankan: pip install -r requirements.txt")
    tokenizer = Tokenizer(
        num_words=vocab_size,
        filters="",  # Jangan hapus <, >, atau tanda baca yang sudah dipisah
        oov_token=SPECIAL_TOKENS["UNK"],
        lower=True,
    )
    tokenizer.fit_on_texts(texts)
    return tokenizer


def encode_and_pad(
    tokenizer: Any,
    src_texts: List[str],
    tgt_texts: List[str],
    cfg: LSTMConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mengubah kalimat menjadi urutan indeks bilangan bulat dan menyamakan panjangnya.
    Untuk teacher forcing:
      - decoder_input  : [start, w1, w2, ..., wn]     (tanpa token terakhir)
      - decoder_target : [w1, w2, ..., wn, end]       (tanpa token pertama)
    """
    enc_seq = tokenizer.texts_to_sequences(src_texts)
    tgt_seq = tokenizer.texts_to_sequences(tgt_texts)

    enc_pad = pad_sequences(enc_seq, maxlen=cfg.max_input_len, padding="post", truncating="post")
    tgt_pad = pad_sequences(tgt_seq, maxlen=cfg.max_target_len, padding="post", truncating="post")

    dec_in = tgt_pad[:, :-1]
    dec_out = tgt_pad[:, 1:]
    return enc_pad, dec_in, dec_out


# ==============================================================================
# TAHAP 4: PEMBAGIAN DATA (TRAIN / VALIDATION / TEST)
# ==============================================================================
def split_dataset(
    enc_pad: np.ndarray,
    dec_in: np.ndarray,
    dec_out: np.ndarray,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Membagi data menjadi latih, validasi, dan uji secara acak terkendali."""
    rng = np.random.default_rng(seed)
    n = len(enc_pad)
    idx = rng.permutation(n)

    n_test = int(n * test_split)
    n_val = int(n * val_split)

    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    return {
        "train": (enc_pad[train_idx], dec_in[train_idx], dec_out[train_idx]),
        "val": (enc_pad[val_idx], dec_in[val_idx], dec_out[val_idx]),
        "test": (enc_pad[test_idx], dec_in[test_idx], dec_out[test_idx]),
    }


# ==============================================================================
# TAHAP 5: ARSITEKTUR BiLSTM ENCODER - BAHDANAU ATTENTION - LSTM DECODER
# ==============================================================================
if TF_AVAILABLE:
    class BahdanauAttention(layers.Layer):
        """
        Additive Attention (Bahdanau et al., 2015):
          score(s_{t-1}, h_i) = v_a^T * tanh(W_1 * h_i + W_2 * s_{t-1})
          alpha_{t,i}         = softmax_i(score(s_{t-1}, h_i))
          c_t                 = sum_i(alpha_{t,i} * h_i)
        """
        def __init__(self, units: int, **kwargs):
            super().__init__(**kwargs)
            self.W1 = layers.Dense(units, name="att_W1")
            self.W2 = layers.Dense(units, name="att_W2")
            self.V = layers.Dense(1, name="att_V")

        def call(self, enc_outputs: tf.Tensor, dec_hidden: tf.Tensor):
            # dec_hidden: (batch, H) -> (batch, 1, H)
            hidden_with_time = tf.expand_dims(dec_hidden, 1)
            score = self.V(tf.nn.tanh(self.W1(enc_outputs) + self.W2(hidden_with_time)))
            attention_weights = tf.nn.softmax(score, axis=1)  # (batch, T_enc, 1)
            context = tf.reduce_sum(attention_weights * enc_outputs, axis=1)
            return context, tf.squeeze(attention_weights, axis=-1)


    class BiLSTMEncoder(Model):
        """Encoder Bidirectional LSTM + Linear Bridge ke ruang hidden decoder."""
        def __init__(self, cfg: LSTMConfig, **kwargs):
            super().__init__(**kwargs)
            self.embedding = layers.Embedding(
                cfg.vocab_size, cfg.embedding_dim, mask_zero=True, name="enc_embedding"
            )
            self.dropout = layers.Dropout(cfg.dropout_rate, name="enc_dropout")
            self.bilstm = layers.Bidirectional(
                layers.LSTM(
                    cfg.hidden_units,
                    return_sequences=True,
                    return_state=True,
                    dropout=cfg.dropout_rate,
                    name="enc_lstm",
                ),
                name="enc_bilstm",
            )
            # Linear bridge menggabungkan state forward & backward (2H -> H)
            self.bridge_h = layers.Dense(cfg.hidden_units, activation="tanh", name="bridge_h")
            self.bridge_c = layers.Dense(cfg.hidden_units, activation="tanh", name="bridge_c")

        def call(self, x: tf.Tensor, training: bool = False):
            x = self.embedding(x)
            x = self.dropout(x, training=training)
            enc_out, fwd_h, fwd_c, bwd_h, bwd_c = self.bilstm(x, training=training)
            h = self.bridge_h(tf.concat([fwd_h, bwd_h], axis=-1))
            c = self.bridge_c(tf.concat([fwd_c, bwd_c], axis=-1))
            return enc_out, h, c


    class AttentionLSTMDecoder(Model):
        """Decoder LSTM satu langkah dengan konteks Bahdanau Attention."""
        def __init__(self, cfg: LSTMConfig, **kwargs):
            super().__init__(**kwargs)
            self.embedding = layers.Embedding(
                cfg.vocab_size, cfg.embedding_dim, mask_zero=True, name="dec_embedding"
            )
            self.dropout = layers.Dropout(cfg.dropout_rate, name="dec_dropout")
            self.attention = BahdanauAttention(cfg.attention_dim, name="bahdanau_attention")
            self.lstm = layers.LSTM(
                cfg.hidden_units,
                return_sequences=True,
                return_state=True,
                dropout=cfg.dropout_rate,
                name="dec_lstm",
            )
            self.fc = layers.Dense(cfg.vocab_size, name="dec_output_dense")

        def call(
            self,
            token_in: tf.Tensor,
            hidden_h: tf.Tensor,
            hidden_c: tf.Tensor,
            enc_outputs: tf.Tensor,
            training: bool = False,
        ):
            context, att_weights = self.attention(enc_outputs, hidden_h)
            x = self.embedding(token_in)  # (batch, 1, D)
            x = self.dropout(x, training=training)
            # Gabungkan embedding token dengan vektor konteks attention
            x = tf.concat([tf.expand_dims(context, 1), x], axis=-1)
            out, h, c = self.lstm(x, initial_state=[hidden_h, hidden_c], training=training)
            out = tf.squeeze(out, axis=1)
            concat_out = tf.concat([out, context], axis=-1)  # (batch, 3H)
            logits = self.fc(concat_out)
            return logits, h, c, att_weights


# ==============================================================================
# TAHAP 6: PELATIHAN MODEL (TRAINING LOOP + EARLY STOPPING)
# ==============================================================================
def compute_masked_loss(loss_obj: Any, y_true: Any, y_pred_logits: Any) -> Any:
    """Menghitung sparse categorical cross-entropy dengan mengabaikan padding (ID 0)."""
    mask = tf.math.logical_not(tf.math.equal(y_true, 0))
    loss_ = loss_obj(y_true, y_pred_logits)
    mask = tf.cast(mask, dtype=loss_.dtype)
    loss_ *= mask
    return tf.reduce_sum(loss_) / (tf.reduce_sum(mask) + 1e-8)


def train_bilstm_model(
    csv_path: str,
    save_dir: str = "saved_models/bilstm_attention",
    cfg: LSTMConfig | None = None,
) -> Dict[str, Any]:
    """Menjalankan pipeline pelatihan penuh Tahap 1 s.d. Tahap 7."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow belum terpasang. Jalankan: pip install -r requirements.txt")

    cfg = cfg or LSTMConfig()
    os.makedirs(save_dir, exist_ok=True)

    # Tahap 1 & 2: Muat dan ekspansi dua arah
    src_texts, tgt_texts, ds_stats = load_and_prepare_dataset(csv_path)

    # Tahap 3: Tokenisasi dan padding
    tokenizer = build_tokenizer(src_texts + tgt_texts, cfg.vocab_size)
    enc_pad, dec_in, dec_out = encode_and_pad(tokenizer, src_texts, tgt_texts, cfg)

    # Tahap 4: Split Train / Val / Test
    splits = split_dataset(enc_pad, dec_in, dec_out, cfg.val_split, cfg.test_split)
    tr_enc, tr_in, tr_out = splits["train"]
    va_enc, va_in, va_out = splits["val"]

    train_ds = tf.data.Dataset.from_tensor_slices((tr_enc, tr_in, tr_out)).shuffle(2048).batch(cfg.batch_size)
    val_ds = tf.data.Dataset.from_tensor_slices((va_enc, va_in, va_out)).batch(cfg.batch_size)

    # Tahap 5: Bangun model
    encoder = BiLSTMEncoder(cfg)
    decoder = AttentionLSTMDecoder(cfg)
    optimizer = tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate, clipnorm=1.0)
    loss_obj = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")

    @tf.function
    def train_step(inp, dec_inputs, dec_targets):
        loss = 0.0
        with tf.GradientTape() as tape:
            enc_out, h, c = encoder(inp, training=True)
            for t in range(dec_inputs.shape[1]):
                token_t = tf.expand_dims(dec_inputs[:, t], 1)
                logits, h, c, _ = decoder(token_t, h, c, enc_out, training=True)
                loss += compute_masked_loss(loss_obj, dec_targets[:, t], logits)
            batch_loss = loss / tf.cast(dec_inputs.shape[1], tf.float32)

        variables = encoder.trainable_variables + decoder.trainable_variables
        gradients = tape.gradient(batch_loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))
        return batch_loss

    @tf.function
    def val_step(inp, dec_inputs, dec_targets):
        loss = 0.0
        enc_out, h, c = encoder(inp, training=False)
        for t in range(dec_inputs.shape[1]):
            token_t = tf.expand_dims(dec_inputs[:, t], 1)
            logits, h, c, _ = decoder(token_t, h, c, enc_out, training=False)
            loss += compute_masked_loss(loss_obj, dec_targets[:, t], logits)
        return loss / tf.cast(dec_inputs.shape[1], tf.float32)

    # Tahap 6: Training loop dengan Early Stopping sederhana
    best_val_loss = float("inf")
    patience = 5
    wait = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr_losses = [float(train_step(b_enc, b_in, b_out)) for b_enc, b_in, b_out in train_ds]
        va_losses = [float(val_step(b_enc, b_in, b_out)) for b_enc, b_in, b_out in val_ds]
        avg_tr = float(np.mean(tr_losses)) if tr_losses else 0.0
        avg_va = float(np.mean(va_losses)) if va_losses else 0.0

        history["train_loss"].append(round(avg_tr, 4))
        history["val_loss"].append(round(avg_va, 4))
        print(f"Epoch {epoch:02d}/{cfg.epochs} | Train Loss: {avg_tr:.4f} | Val Loss: {avg_va:.4f} | {time.time()-t0:.1f}s")

        if avg_va < best_val_loss:
            best_val_loss = avg_va
            wait = 0
            encoder.save_weights(os.path.join(save_dir, "encoder.weights.h5"))
            decoder.save_weights(os.path.join(save_dir, "decoder.weights.h5"))
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping terpicu pada epoch {epoch}.")
                break

    # Tahap 7: Simpan tokenizer & metadata
    with open(os.path.join(save_dir, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, indent=2)
    with open(os.path.join(save_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": ds_stats, "history": history, "best_val_loss": round(best_val_loss, 4)}, f, indent=2)

    return {"dataset": ds_stats, "best_val_loss": round(best_val_loss, 4), "save_dir": save_dir}


# ==============================================================================
# TAHAP 8: INFERENSI STEP-BY-STEP DENGAN JEJAK (TRACE) & ATTENTION WEIGHTS
# ==============================================================================
class BiLSTMTranslatorService:
    """Wrapper layanan inferensi yang menampilkan setiap tahapan ke frontend."""

    def __init__(self, model_dir: str = "saved_models/bilstm_attention"):
        self.model_dir = model_dir
        self.loaded = False
        self.cfg = LSTMConfig()
        self.tokenizer = None
        self.encoder = None
        self.decoder = None
        self.idx_to_word: Dict[int, str] = {}

        if TF_AVAILABLE and os.path.isfile(os.path.join(model_dir, "tokenizer.pkl")):
            self._load()

    def _load(self) -> None:
        with open(os.path.join(self.model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.cfg = LSTMConfig(**json.load(f))
        with open(os.path.join(self.model_dir, "tokenizer.pkl"), "rb") as f:
            self.tokenizer = pickle.load(f)
        self.idx_to_word = {idx: word for word, idx in self.tokenizer.word_index.items()}

        self.encoder = BiLSTMEncoder(self.cfg)
        self.decoder = AttentionLSTMDecoder(self.cfg)
        # Inisialisasi graph sebelum memuat bobot
        dummy_enc = tf.zeros((1, self.cfg.max_input_len), dtype=tf.int32)
        dummy_tok = tf.zeros((1, 1), dtype=tf.int32)
        enc_out, h, c = self.encoder(dummy_enc, training=False)
        self.decoder(dummy_tok, h, c, enc_out, training=False)

        self.encoder.load_weights(os.path.join(self.model_dir, "encoder.weights.h5"))
        self.decoder.load_weights(os.path.join(self.model_dir, "decoder.weights.h5"))
        self.loaded = True

    def translate(self, text: str, direction: str = "en-id") -> Dict[str, Any]:
        """Menjalankan inferensi dan mengembalikan output beserta trace tahapan."""
        t0 = time.perf_counter()
        if not self.loaded:
            raise RuntimeError(
                "Model BiLSTM lokal belum dilatih. Jalankan: python model_lstm_pipeline.py "
                "atau gunakan mode Pre-trained OPUS-MT."
            )

        # Tahap 1: Normalisasi & penambahan penanda arah
        cleaned = clean_text(text)
        dir_token = SPECIAL_TOKENS["TO_ID"] if direction == "en-id" else SPECIAL_TOKENS["TO_EN"]
        tagged_input = f"{dir_token} {cleaned}"
        source_tokens = tagged_input.split()

        # Tahap 2: Tokenisasi & Padding
        seq = self.tokenizer.texts_to_sequences([tagged_input])
        padded = pad_sequences(seq, maxlen=self.cfg.max_input_len, padding="post", truncating="post")

        # Tahap 3: Encoding BiLSTM
        enc_out, h, c = self.encoder(tf.convert_to_tensor(padded, dtype=tf.int32), training=False)

        # Tahap 4: Decoding + Bahdanau Attention (Greedy)
        start_id = self.tokenizer.word_index.get(SPECIAL_TOKENS["START"], 1)
        end_id = self.tokenizer.word_index.get(SPECIAL_TOKENS["END"], 2)
        dec_input = tf.expand_dims([start_id], 0)

        output_tokens: List[str] = []
        attention_matrix: List[List[float]] = []

        for _ in range(self.cfg.max_target_len - 1):
            logits, h, c, att_w = self.decoder(dec_input, h, c, enc_out, training=False)
            pred_id = int(tf.argmax(logits[0]).numpy())
            if pred_id == end_id or pred_id == 0:
                break
            word = self.idx_to_word.get(pred_id, SPECIAL_TOKENS["UNK"])
            output_tokens.append(word)
            # Potong bobot attention hanya sebatas token aktif sumber
            active_len = min(len(source_tokens), self.cfg.max_input_len)
            attention_matrix.append([round(float(v), 4) for v in att_w[0].numpy()[:active_len]])
            dec_input = tf.expand_dims([pred_id], 0)

        # Tahap 5: Post-processing teks
        result = " ".join(output_tokens)
        result = re.sub(r"\s+([?.!,;:])", r"\1", result)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "engine": "BiLSTM Encoder-Decoder + Bahdanau Attention",
            "direction": direction,
            "translation": result,
            "latency_ms": latency_ms,
            "attention": {
                "source_tokens": source_tokens[: self.cfg.max_input_len],
                "target_tokens": output_tokens,
                "weights": attention_matrix,
            },
            "stages": [
                {"step": 1, "name": "Normalisasi & Penanda Arah", "detail": tagged_input},
                {"step": 2, "name": "Tokenisasi Kata", "detail": source_tokens},
                {"step": 3, "name": "Pemetaan ID & Padding (20 token)", "detail": padded[0].tolist()},
                {"step": 4, "name": "Encoding BiLSTM (2×256 unit → 512 dim)", "detail": f"Tensor konteks shape {list(enc_out.shape)}"},
                {"step": 5, "name": "Decoding LSTM + Bahdanau Attention", "detail": f"{len(output_tokens)} langkah dekoding autoregresif"},
                {"step": 6, "name": "Detokenisasi & Output Akhir", "detail": result},
            ],
        }


def compute_bleu(reference: str, hypothesis: str) -> float | None:
    """Menghitung skor BLEU kalimat (0-100) dengan smoothing."""
    if not NLTK_AVAILABLE:
        return None
    ref_tokens = [clean_text(reference).split()]
    hyp_tokens = clean_text(hypothesis).split()
    if not hyp_tokens:
        return 0.0
    smooth = SmoothingFunction().method1
    return round(sentence_bleu(ref_tokens, hyp_tokens, smoothing_function=smooth) * 100, 2)


if __name__ == "__main__":
    default_csv = "sample_dataset.csv"
    if os.path.isfile(default_csv):
        print("Memulai pelatihan BiLSTM + Bahdanau Attention pada sample_dataset.csv ...")
        summary = train_bilstm_model(default_csv)
        print("Selesai:", json.dumps(summary, indent=2))
    else:
        print("File sample_dataset.csv tidak ditemukan.")
