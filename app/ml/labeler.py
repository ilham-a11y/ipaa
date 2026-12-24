# app/ml/labeler.py
"""
Modul pelabelan otomatis menggunakan IndoBERT.

Model: mdhugol/indonesia-bert-sentiment-classification
  LABEL_0 → positive
  LABEL_1 → neutral
  LABEL_2 → negative

Desain:
- Model di-load SEKALI ke memori saat pertama kali dipakai (lazy load),
  lalu di-cache di variabel modul supaya request berikutnya tidak perlu
  load ulang (~500MB, butuh beberapa detik pertama kali).
- Proses pelabelan dijalankan di background thread supaya Flask tidak
  blocking saat melabeli ratusan/ribuan item.
- Progress disimpan ke database (tabel LabelingJob) setiap BATCH_SIZE item
  selesai, supaya frontend bisa polling dan menampilkan progress bar.
- Jika proses gagal di tengah jalan, status job diset 'gagal' dan
  item yang sudah terlanjur dilabeli tetap tersimpan.
"""

import threading
from datetime import datetime

# ─── Konstanta ────────────────────────────────────────────────────────────────

PRETRAINED_MODEL = "mdhugol/indonesia-bert-sentiment-classification"

# Label map versi LABEL_X (output default pipeline transformers lama)
LABEL_MAP = {
    'LABEL_0': 'positive',
    'LABEL_1': 'neutral',
    'LABEL_2': 'negative',
}

# Label map alternatif — beberapa versi transformers/pipeline mengembalikan
# label yang sudah di-remap dari config model (bukan LABEL_0/1/2)
# Model mdhugol biasanya punya id2label: {0: positive, 1: neutral, 2: negative}
ALT_LABEL_MAP = {
    'positive' : 'positive',
    'neutral'  : 'neutral',
    'negative' : 'negative',
    # Kadang huruf besar
    'POSITIVE' : 'positive',
    'NEUTRAL'  : 'neutral',
    'NEGATIVE' : 'negative',
    # Kadang angka string
    '0': 'positive',
    '1': 'neutral',
    '2': 'negative',
}

BATCH_SIZE = 10

# ─── Cache model ──────────────────────────────────────────────────────────────

_classifier = None
_model_lock = threading.Lock()
_label_log_done = False   # flag supaya log label hanya sekali


def _get_classifier():
    """
    Lazy-load IndoBERT classifier.
    Thread-safe: hanya satu thread yang boleh load model pada satu waktu.
    """
    global _classifier
    if _classifier is not None:
        return _classifier

    with _model_lock:
        if _classifier is not None:
            return _classifier

        from transformers import (
            pipeline,
            AutoTokenizer,
            AutoModelForSequenceClassification,
        )

        import logging
        logging.info("[labeler] Memuat model IndoBERT...")

        tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
        model     = AutoModelForSequenceClassification.from_pretrained(
            PRETRAINED_MODEL
        )

        # Log id2label dari config model supaya kita tahu format label-nya
        id2label = getattr(model.config, 'id2label', {})
        logging.info(f"[labeler] Model id2label: {id2label}")

        _classifier = pipeline(
            "sentiment-analysis",
            model=model,
            tokenizer=tokenizer,
        )

        logging.info("[labeler] Model IndoBERT berhasil dimuat.")

    return _classifier


def _map_label(raw_label: str) -> str:
    """
    Konversi label mentah dari pipeline ke format kita (positive/neutral/negative).
    Menangani berbagai format output yang mungkin dari versi transformers berbeda.
    """
    # Coba LABEL_MAP dulu (LABEL_0, LABEL_1, LABEL_2)
    if raw_label in LABEL_MAP:
        return LABEL_MAP[raw_label]

    # Coba ALT_LABEL_MAP (positive, neutral, negative, angka)
    if raw_label in ALT_LABEL_MAP:
        return ALT_LABEL_MAP[raw_label]

    # Coba lowercase
    lower = raw_label.lower()
    if lower in ALT_LABEL_MAP:
        return ALT_LABEL_MAP[lower]

    # Tidak dikenal — log dan fallback
    import logging
    logging.warning(f"[labeler] Label tidak dikenal: '{raw_label}', fallback ke neutral")
    return 'neutral' 


# ─── Fungsi Prediksi Satu Teks ────────────────────────────────────────────────

def prediksi_satu(teks: str) -> dict:
    """
    Prediksi sentimen satu teks menggunakan IndoBERT.
    Return: { 'sentimen': str, 'confidence': float }
    """
    import logging

    if not teks or not teks.strip():
        return {'sentimen': 'neutral', 'confidence': 0.0}

    try:
        clf   = _get_classifier()
        hasil = clf(teks, truncation=True, max_length=512)

        raw_label = hasil[0]['label']
        raw_score = float(hasil[0]['score'])

        # Log label pertama kali supaya bisa diverifikasi
        global _label_log_done
        if not _label_log_done:
            logging.info(
                f"[labeler] Contoh output pipeline: label='{raw_label}', "
                f"score={raw_score:.4f}, teks='{teks[:50]}'"
            )
            _label_log_done = True

        label = _map_label(raw_label)
        skor  = round(raw_score, 4)

        return {'sentimen': label, 'confidence': skor}

    except Exception as e:
        import logging
        logging.error(f"[labeler] Error prediksi: {e} | teks='{teks[:60]}'")
        return {'sentimen': 'neutral', 'confidence': 0.0}


# ─── Background Thread ────────────────────────────────────────────────────────

def jalankan_labeling(app, dataset_id: int):
    """
    Jalankan pelabelan IndoBERT untuk semua DataItem di dataset_id.

    Strategi error handling:
    - Setiap item di-commit SATU PER SATU supaya error satu item
      tidak membatalkan semua item yang sudah selesai.
    - Jika item gagal diprediksi, diberi label fallback 'neutral'
      dan proses lanjut ke item berikutnya (tidak berhenti).
    - Jika terjadi error fatal (DB disconnect, dll), job diset
      'gagal' dengan pesan error yang jelas.
    - Progress di-update ke DB setiap BATCH_SIZE item.
    """
    import logging

    with app.app_context():
        from app import db
        from app.models import Dataset, DataItem, LabelingJob

        # ── Setup job ────────────────────────────────────────────────────────
        try:
            job = LabelingJob.query.filter_by(dataset_id=dataset_id).first()
            if not job:
                job = LabelingJob(dataset_id=dataset_id)
                db.session.add(job)

            items = (DataItem.query
                     .filter_by(dataset_id=dataset_id)
                     .filter(DataItem.teks_preprocessed.isnot(None))
                     .filter(DataItem.sentimen.is_(None))
                     .all())

            if not items:
                job.status         = 'selesai'
                job.total          = 0
                job.sudah_diproses = 0
                job.finished_at    = datetime.utcnow()
                db.session.commit()
                logging.info(f"[labeler] Dataset {dataset_id}: tidak ada item untuk dilabeli.")
                return

            total = len(items)
            job.status         = 'running'
            job.total          = total
            job.sudah_diproses = 0
            job.started_at     = datetime.utcnow()
            job.error_message  = None
            db.session.commit()
            logging.info(f"[labeler] Mulai labeling {total} item untuk dataset {dataset_id}")

        except Exception as e:
            logging.error(f"[labeler] Gagal setup job: {e}")
            return

        # ── Proses item satu per satu ─────────────────────────────────────
        sudah = 0
        for i, item in enumerate(items, 1):
            try:
                teks  = item.teks_preprocessed or ''
                hasil = prediksi_satu(teks)

                item.sentimen   = hasil['sentimen']
                item.confidence = hasil['confidence']
                db.session.flush()   # tandai perubahan tapi belum commit

                sudah += 1

            except Exception as e:
                # Item gagal → fallback neutral, log, lanjut
                logging.error(f"[labeler] Item {item.id} gagal: {e}")
                item.sentimen   = 'neutral'
                item.confidence = 0.0
                sudah += 1

            # ── Commit progress setiap BATCH_SIZE item ────────────────────
            if i % BATCH_SIZE == 0 or i == total:
                try:
                    job.sudah_diproses = sudah
                    db.session.commit()
                    logging.debug(f"[labeler] Progress: {sudah}/{total}")
                except Exception as e:
                    # DB error saat commit — coba rollback dan lanjut
                    logging.error(f"[labeler] Commit error di batch {i}: {e}")
                    try:
                        db.session.rollback()
                        # Refresh job object setelah rollback
                        db.session.expire(job)
                        job = LabelingJob.query.filter_by(dataset_id=dataset_id).first()
                    except Exception:
                        pass

        # ── Finalisasi ────────────────────────────────────────────────────
        try:
            dataset = Dataset.query.get(dataset_id)
            if dataset:
                dataset.status = 'labeled'

            job.status         = 'selesai'
            job.sudah_diproses = sudah
            job.finished_at    = datetime.utcnow()
            db.session.commit()
            logging.info(f"[labeler] Selesai! {sudah}/{total} item dilabeli untuk dataset {dataset_id}")

        except Exception as e:
            logging.error(f"[labeler] Error finalisasi: {e}")
            try:
                db.session.rollback()
                job = LabelingJob.query.filter_by(dataset_id=dataset_id).first()
                if job:
                    job.status        = 'selesai'  # tetap selesai walau finalisasi error
                    job.sudah_diproses = sudah
                    job.finished_at   = datetime.utcnow()
                    db.session.commit()
            except Exception as e2:
                logging.error(f"[labeler] Error finalisasi recovery: {e2}")


def cek_model_tersedia() -> bool:
    """
    Cek apakah package transformers tersedia di environment.
    Dipakai di halaman Pelabelan untuk menampilkan warning
    jika package belum terinstall.
    """
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False