# app/ml/predictor.py
"""
Prediksi sentimen real-time untuk komentar TikTok (CrawlComment).

Alur preprocessing HARUS konsisten dengan pipeline training (trainer.py):
  clean_text → normalisasi_teks → hapus_stopword → bersihkan_untuk_model → TF-IDF → SVM
"""

import joblib
import os
import numpy as np
from flask import current_app

from app.ml.normalisasi import (
    clean_text,
    normalisasi_teks,
    hapus_stopword,
    bersihkan_untuk_model,
)


def load_model():
    """Load model SVM dan vectorizer dari file .pkl."""
    model_path      = current_app.config['MODEL_PATH']
    vectorizer_path = current_app.config['VECTORIZER_PATH']

    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None

    model      = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_text(teks: str) -> dict | None:
    """
    Prediksi sentimen dari satu teks komentar TikTok.

    Preprocessing pipeline (sama persis dengan training):
        1. clean_text           → lowercase, hapus mention/URL/hashtag/karakter aneh
        2. normalisasi_teks     → konversi slang ke bentuk baku
        3. hapus_stopword       → Sastrawi stopword removal
        4. bersihkan_untuk_model → hapus sisa emoji/simbol sebelum TF-IDF
        5. TF-IDF transform
        6. SVM predict_proba
        7. Ambil label dengan probabilitas tertinggi

    Return:
        dict: {
            'sentimen'         : str,   # positive / neutral / negative
            'confidence'       : float, # persentase keyakinan (0–100)
            'proba'            : dict,  # {kelas: pct} semua kelas
            'teks_normalisasi' : str,   # representasi final yang dipakai model
        }
        None jika model belum tersedia.
    """
    model, vectorizer = load_model()
    if model is None:
        return None

    # Pipeline preprocessing
    teks_bersih = clean_text(teks)
    teks_bersih = normalisasi_teks(teks_bersih)
    teks_bersih = hapus_stopword(teks_bersih)
    teks_final  = bersihkan_untuk_model(teks_bersih)

    # Transformasi TF-IDF
    vec = vectorizer.transform([teks_final])

    # Prediksi probabilitas
    proba_arr = model.predict_proba(vec)[0]
    classes   = model.classes_

    # Label dari probabilitas tertinggi
    best_idx   = int(np.argmax(proba_arr))
    label      = classes[best_idx]
    confidence = round(float(proba_arr[best_idx]) * 100, 1)

    proba_dict = {
        cls: round(float(prob) * 100, 1)
        for cls, prob in zip(classes, proba_arr)
    }

    return {
        'sentimen'         : label,
        'confidence'       : confidence,
        'proba'            : proba_dict,
        'teks_normalisasi' : teks_final,
    }