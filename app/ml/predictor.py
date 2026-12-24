# app/ml/predictor.py
"""
Prediksi sentimen untuk komentar TikTok (CrawlComment).

Alur preprocessing HARUS konsisten dengan pipeline training (trainer.py):
  clean_text → normalisasi_teks → hapus_stopword → bersihkan_untuk_model → TF-IDF → SVM
"""

import io
import os

from flask import current_app

from app import db
from app.ml.normalisasi import (
    clean_text,
    normalisasi_teks,
    hapus_stopword,
    bersihkan_untuk_model,
)
from app.models import ModelTersimpan

# Model yang sedang ada di memori. 'versi' = id baris ModelTersimpan,
# atau 'bawaan' untuk file di folder model/.
_cache = {'versi': None, 'model': None, 'vectorizer': None}


def load_model():
    """
    Ambil model SVM dan vectorizer: hasil training terbaru dari database,
    atau model bawaan bila belum pernah training. Dibaca ulang hanya bila
    versinya berubah.
    """
    versi = db.session.query(db.func.max(ModelTersimpan.id)).scalar() or 'bawaan'
    if _cache['versi'] == versi:
        return _cache['model'], _cache['vectorizer']

    import joblib

    if versi == 'bawaan':
        model_path      = current_app.config['MODEL_PATH']
        vectorizer_path = current_app.config['VECTORIZER_PATH']
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            return None, None
        model      = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
    else:
        baris      = db.session.get(ModelTersimpan, versi)
        model      = joblib.load(io.BytesIO(baris.model))
        vectorizer = joblib.load(io.BytesIO(baris.vectorizer))

    _cache.update(versi=versi, model=model, vectorizer=vectorizer)
    return model, vectorizer


def siapkan_teks(teks: str) -> str:
    """Preprocessing lengkap satu komentar. String kosong = tidak ada teks bermakna."""
    return bersihkan_untuk_model(
        hapus_stopword(normalisasi_teks(clean_text(str(teks))))
    )


def predict_batch(teks_siap: list) -> list | None:
    """
    Prediksi banyak teks sekaligus.

    Parameter:
        teks_siap: list teks hasil siapkan_teks(), tidak boleh kosong
    Return:
        list of {'sentimen': str, 'confidence': float (0–100)} dengan urutan
        yang sama, atau None jika model belum tersedia.
    """
    model, vectorizer = load_model()
    if model is None:
        return None
    if not teks_siap:
        return []

    proba = model.predict_proba(vectorizer.transform(teks_siap))
    hasil = []
    for baris in proba:
        terbaik = int(baris.argmax())
        hasil.append({
            'sentimen'  : str(model.classes_[terbaik]),
            'confidence': round(float(baris[terbaik]) * 100, 1),
        })
    return hasil
