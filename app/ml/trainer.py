# app/ml/trainer.py
"""
Modul training model SVM + TF-IDF.

Input: DataFrame dengan kolom 'full_text' (teks_preprocessed) dan 'sentimen'
       — sudah konsisten dengan output labeler.py (IndoBERT).

Pipeline:
  TF-IDF Vectorizer (max_features=5000, ngram (1,2), sublinear_tf)
  → SVM (kernel=rbf, C=1.0, gamma=scale, probability=True)
  → Evaluasi (accuracy, precision, recall, f1, report, confusion matrix)
  → Kembalikan model & vectorizer sebagai bytes joblib (disimpan ke database)
"""

import io
import json


def _ke_bytes(objek) -> bytes:
    import joblib
    buffer = io.BytesIO()
    joblib.dump(objek, buffer, compress=3)
    return buffer.getvalue()


def train_model(df) -> dict:
    """
    Latih model SVM dengan TF-IDF dari DataFrame berlabel.

    Parameter:
        df (DataFrame): wajib punya kolom 'full_text' dan 'sentimen'.
                        'full_text' berisi teks_preprocessed dari DataItem
                        (sudah melalui cleaning + normalisasi + stopword).

    Return:
        dict: {
            'akurasi', 'precision', 'recall', 'f1',
            'report_json', 'confusion_json',
            'model_bytes', 'vectorizer_bytes'
        }
    """
    # Diimpor di sini supaya halaman lain tidak ikut menunggu scikit-learn dimuat
    from sklearn.svm import SVC
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, classification_report, confusion_matrix,
    )

    X = df['full_text'].astype(str)
    y = df['sentimen'].astype(str)

    # Split 80:20, stratified supaya distribusi kelas terjaga
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF Vectorizer — unigram + bigram
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,       # gunakan log(tf) supaya frekuensi tinggi tidak mendominasi
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # SVM dengan kernel RBF
    model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,        # aktifkan agar bisa dapat skor keyakinan
        random_state=42,
        class_weight='balanced', # tangani ketidakseimbangan kelas
    )
    model.fit(X_train_vec, y_train)

    # Evaluasi pada test set
    y_pred = model.predict(X_test_vec)

    akurasi   = round(accuracy_score(y_test, y_pred) * 100, 2)
    precision = round(
        precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2
    )
    recall    = round(
        recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2
    )
    f1        = round(
        f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2
    )

    report_dict = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(
        y_test, y_pred, labels=model.classes_
    ).tolist()

    return {
        'akurasi'        : akurasi,
        'precision'      : precision,
        'recall'         : recall,
        'f1'             : f1,
        'report_json'    : json.dumps(report_dict),
        'confusion_json' : json.dumps({
            'labels': list(model.classes_),
            'matrix': cm,
        }),
        'model_bytes'      : _ke_bytes(model),
        'vectorizer_bytes' : _ke_bytes(vectorizer),
    }
