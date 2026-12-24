# app/ml/labeler.py
"""
Pelabelan otomatis menggunakan IndoBERT.

Model: mdhugol/indonesia-bert-sentiment-classification
  LABEL_0 → positive
  LABEL_1 → neutral
  LABEL_2 → negative

Ada dua cara menjalankan model yang sama:
- 'lokal' : transformers + torch di komputer sendiri (requirements-lokal.txt).
- 'hf'    : lewat API Hugging Face, memakai env HF_TOKEN. Untuk Vercel, karena
            torch terlalu besar untuk dibundel di sana.

Modul ini hanya memprediksi. Penyimpanan ke database dan progresnya diurus
app/routes/admin.py, sepotong demi sepotong, karena Vercel tidak menjalankan
background thread setelah response dikirim.
"""

import importlib.util
import threading
from concurrent.futures import ThreadPoolExecutor

from flask import current_app

# ─── Konstanta ────────────────────────────────────────────────────────────────

PRETRAINED_MODEL = "mdhugol/indonesia-bert-sentiment-classification"
HF_API_DEFAULT   = f"https://router.huggingface.co/hf-inference/models/{PRETRAINED_MODEL}"

LABEL_MAP = {
    'label_0' : 'positive',
    'label_1' : 'neutral',
    'label_2' : 'negative',
    'positive': 'positive',
    'neutral' : 'neutral',
    'negative': 'negative',
}

MAKS_KARAKTER = 1000   # batas model 512 token; komentar TikTok jauh lebih pendek
JUMLAH_WORKER = 8      # request paralel ke Hugging Face


class LabelingError(Exception):
    """Pelabelan tidak bisa dilanjutkan sebelum ada yang diperbaiki."""


class LabelingSibuk(Exception):
    """Gangguan sementara (model sedang dimuat, limit, jaringan). Boleh dicoba lagi."""


# ─── Pemilihan mesin ──────────────────────────────────────────────────────────

def mesin_aktif() -> str | None:
    """'lokal', 'hf', atau None bila keduanya belum disiapkan."""
    if all(importlib.util.find_spec(m) for m in ('torch', 'transformers')):
        return 'lokal'
    if current_app.config['HF_TOKEN']:
        return 'hf'
    return None


def _map_label(label_mentah: str) -> str:
    label = LABEL_MAP.get(str(label_mentah).lower())
    if label is None:
        raise LabelingError(f"Label dari model tidak dikenal: '{label_mentah}'")
    return label


# ─── Mesin lokal ──────────────────────────────────────────────────────────────

_classifier = None
_model_lock = threading.Lock()


def _get_classifier():
    """Muat IndoBERT sekali saja (unduhan pertama sekitar 500 MB)."""
    global _classifier
    with _model_lock:
        if _classifier is None:
            from transformers import pipeline
            _classifier = pipeline('text-classification', model=PRETRAINED_MODEL)
    return _classifier


def _prediksi_lokal(teks: list) -> list:
    hasil = _get_classifier()(teks, truncation=True, max_length=512)
    return [(h['label'], h['score']) for h in hasil]


# ─── Mesin Hugging Face ───────────────────────────────────────────────────────

def _satu_hf(sesi, url: str, teks: str):
    """Return (label, skor) untuk satu teks, atau exception sebagai nilai."""
    import requests

    try:
        res = sesi.post(url, json={'inputs': teks}, timeout=30)
    except requests.RequestException:
        return LabelingSibuk('Hugging Face tidak merespons.')

    if res.status_code == 429 or res.status_code >= 500:
        return LabelingSibuk(f'Hugging Face sedang sibuk (HTTP {res.status_code}).')
    if res.status_code in (401, 403):
        return LabelingError(
            'HF_TOKEN ditolak. Pastikan token benar dan punya izin '
            '"Make calls to Inference Providers".'
        )
    if res.status_code == 402:
        return LabelingError('Kuota Hugging Face bulan ini sudah habis.')
    if res.status_code != 200:
        return LabelingError(f'Hugging Face HTTP {res.status_code}: {res.text[:150]}')

    try:
        data = res.json()
        # Bentuk respons: [[{label, score}, ...]] atau [{label, score}, ...]
        if data and isinstance(data[0], list):
            data = data[0]
        terbaik = max(data, key=lambda d: d['score'])
        return terbaik['label'], terbaik['score']
    except (ValueError, KeyError, IndexError, TypeError):
        return LabelingError(f'Respons Hugging Face tidak dikenali: {res.text[:150]}')


def _prediksi_hf(teks: list) -> list:
    import requests

    url = current_app.config['HF_API_URL'] or HF_API_DEFAULT
    with requests.Session() as sesi, ThreadPoolExecutor(JUMLAH_WORKER) as pool:
        sesi.headers['Authorization'] = f"Bearer {current_app.config['HF_TOKEN']}"
        return list(pool.map(lambda t: _satu_hf(sesi, url, t), teks))


# ─── Fungsi utama ─────────────────────────────────────────────────────────────

def prediksi_batch(teks: list) -> list:
    """
    Prediksi sentimen beberapa teks.

    Return: list dengan urutan yang sama. Tiap elemen berupa
        {'sentimen': str, 'confidence': float (0–1)}, atau
        LabelingError / LabelingSibuk bila teks itu gagal diprediksi.
    Teks yang gagal sengaja TIDAK diberi label 'neutral', supaya gangguan API
    tidak diam-diam mengotori data training.
    """
    teks  = [t[:MAKS_KARAKTER] for t in teks]
    mesin = mesin_aktif()
    if mesin == 'lokal':
        mentah = _prediksi_lokal(teks)
    elif mesin == 'hf':
        mentah = _prediksi_hf(teks)
    else:
        raise LabelingError('Mesin IndoBERT belum disiapkan.')

    hasil = []
    for m in mentah:
        if isinstance(m, Exception):
            hasil.append(m)
            continue
        try:
            hasil.append({'sentimen': _map_label(m[0]), 'confidence': round(float(m[1]), 4)})
        except LabelingError as e:
            hasil.append(e)
    return hasil
