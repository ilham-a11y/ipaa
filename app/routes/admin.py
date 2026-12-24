# app/routes/admin.py
import json
import time
from datetime import datetime

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, flash, jsonify, current_app
)
from flask_login import login_user, logout_user, login_required, current_user
from sqlalchemy import func
from werkzeug.utils import secure_filename

from app import db
from app.models import (
    Admin, Dataset, DataItem, LabelingJob, ModelMetric,
    ApifySetting, ModelTersimpan,
)
from app.utils import hitung_sentimen
from app.ml.normalisasi import preprocess_full
from app.ml.trainer import train_model
from app.ml.labeler import LabelingError, LabelingSibuk, mesin_aktif, prediksi_batch
import app.tiktok_apify as tiktok_apify
from app.tiktok_apify import ApifyNotConfigured

admin_bp = Blueprint('admin', __name__)

# Preprocessing dan pelabelan dikerjakan sepotong per request, bukan di
# background thread: di Vercel, thread berhenti begitu response terkirim.
# Halaman admin memanggil endpoint proses berulang-ulang sampai selesai.
DETIK_PER_REQUEST = 10


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_dataset_aktif():
    """Ambil dataset aktif, atau None jika belum ada."""
    return Dataset.query.filter_by(is_aktif=True).first()


def _allowed_file(filename):
    return (
        '.' in filename and
        filename.rsplit('.', 1)[1].lower() in
        current_app.config.get('ALLOWED_EXTENSIONS', {'csv'})
    )


def _auto_detect_kolom(df):
    """
    Auto-detect nama kolom dari CSV mentah.
    Return dict: { 'teks': str, 'username': str|None, 'tanggal': str|None }
    atau raise ValueError jika kolom teks tidak ditemukan.
    """
    cols = [c.lower().strip() for c in df.columns]
    col_map = {c.lower().strip(): c for c in df.columns}

    # Kolom teks — wajib
    KANDIDAT_TEKS = ['full_text', 'text', 'teks', 'komentar',
                     'comment', 'content', 'tweet']
    kolom_teks = next(
        (col_map[c] for c in KANDIDAT_TEKS if c in cols), None
    )
    if not kolom_teks:
        raise ValueError(
            f'Kolom teks tidak ditemukan. Pastikan CSV punya salah satu kolom: '
            f'{", ".join(KANDIDAT_TEKS)}. Kolom yang ada: {", ".join(df.columns.tolist())}'
        )

    # Kolom username — opsional
    KANDIDAT_USER = ['username', 'user', 'author', 'unique_id',
                     'uniqueid', 'nama', 'name']
    kolom_user = next(
        (col_map[c] for c in KANDIDAT_USER if c in cols), None
    )

    # Kolom tanggal — opsional
    KANDIDAT_TGL = ['created_at', 'tanggal', 'date', 'waktu',
                    'time', 'createtimeiso', 'timestamp']
    kolom_tgl = next(
        (col_map[c] for c in KANDIDAT_TGL if c in cols), None
    )

    return {
        'teks'    : kolom_teks,
        'username': kolom_user,
        'tanggal' : kolom_tgl,
    }


# ─── Auth ─────────────────────────────────────────────────────────────────────

@admin_bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('admin.dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        admin    = Admin.query.filter_by(username=username).first()

        if admin and admin.check_password(password):
            login_user(admin)
            return redirect(url_for('admin.dashboard'))
        flash('Username atau password salah.', 'danger')

    return render_template('admin/login.html')


@admin_bp.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('admin.login'))


# ─── Dashboard ────────────────────────────────────────────────────────────────

@admin_bp.route('/dashboard')
@login_required
def dashboard():
    dataset  = _get_dataset_aktif()
    stats    = {}
    metrik   = None

    if dataset:
        jumlah = hitung_sentimen(dataset.id)
        total  = sum(jumlah.values())
        stats = {
            'total'   : DataItem.query.filter_by(dataset_id=dataset.id).count(),
            'labeled' : total,
            **jumlah,
            'pos_pct' : round(jumlah['positive'] / total * 100, 1) if total else 0,
            'neg_pct' : round(jumlah['negative'] / total * 100, 1) if total else 0,
            'neu_pct' : round(jumlah['neutral']  / total * 100, 1) if total else 0,
        }
        metrik = ModelMetric.query.filter_by(dataset_id=dataset.id).first()

    total_dataset = Dataset.query.count()

    return render_template(
        'admin/dashboard.html',
        dataset=dataset,
        stats=stats,
        metrik=metrik,
        total_dataset=total_dataset,
    )


# ─── Kelola Data (CRUD + Upload Modal) ───────────────────────────────────────

@admin_bp.route('/kelola')
@login_required
def kelola():
    dataset = _get_dataset_aktif()
    items   = None
    stats   = {'total': 0}

    cari = request.args.get('cari', '').strip()
    page = request.args.get('page', 1, type=int)

    if dataset:
        query = DataItem.query.filter_by(dataset_id=dataset.id)
        if cari:
            query = query.filter(DataItem.teks_asli.ilike(f'%{cari}%'))
        items = query.order_by(DataItem.id.desc()).paginate(
            page=page, per_page=20, error_out=False
        )
        total = DataItem.query.filter_by(dataset_id=dataset.id).count()

        jumlah_akun = (db.session.query(func.count(func.distinct(DataItem.username)))
                       .filter(DataItem.dataset_id == dataset.id)
                       .filter(DataItem.username.isnot(None))
                       .filter(DataItem.username != '-')
                       .filter(DataItem.username != '')
                       .scalar()) or 0

        stats = {'total': total, 'jumlah_akun': jumlah_akun}

    return render_template(
        'admin/kelola.html',
        dataset=dataset,
        items=items,
        stats=stats,
        cari=cari,
    )


@admin_bp.route('/kelola/upload', methods=['POST'])
@login_required
def kelola_upload():
    """
    Terima upload CSV mentah dari modal di halaman Kelola Data.
    Auto-detect kolom, simpan ke DataItem, set status dataset='uploaded'.
    """
    topik = request.form.get('topik', '').strip()
    file  = request.files.get('file')

    if not topik:
        flash('Nama topik wajib diisi.', 'danger')
        return redirect(url_for('admin.kelola'))

    if not file or file.filename == '':
        flash('Pilih file CSV terlebih dahulu.', 'danger')
        return redirect(url_for('admin.kelola'))

    if not _allowed_file(file.filename):
        flash('Hanya file .csv yang diizinkan.', 'danger')
        return redirect(url_for('admin.kelola'))

    import pandas as pd

    # Dibaca langsung dari request, tanpa disimpan ke disk
    filename = secure_filename(file.filename) or 'dataset.csv'
    try:
        df = pd.read_csv(file.stream)
    except Exception as e:
        flash(f'Gagal membaca CSV: {str(e)}', 'danger')
        return redirect(url_for('admin.kelola'))

    # Auto-detect kolom
    try:
        kolom = _auto_detect_kolom(df)
    except ValueError as e:
        flash(str(e), 'danger')
        return redirect(url_for('admin.kelola'))

    # Bersihkan teks kosong/false. dropna harus sebelum astype(str), karena
    # astype mengubah sel kosong menjadi teks 'nan'.
    df = df.dropna(subset=[kolom['teks']])
    df[kolom['teks']] = df[kolom['teks']].astype(str).str.lower().str.strip()
    df = df[~df[kolom['teks']].isin(['', 'false'])]
    df = df.drop_duplicates(subset=[kolom['teks']])
    df = df.reset_index(drop=True)

    if len(df) < 5:
        flash('Dataset terlalu sedikit (minimal 5 baris valid).', 'danger')
        return redirect(url_for('admin.kelola'))

    try:
        # Nonaktifkan dataset lama jika ada
        Dataset.query.update({Dataset.is_aktif: False})

        dataset = Dataset(
            nama_file  = filename,
            topik      = topik,
            jumlah_data= len(df),
            is_aktif   = True,
            status     = 'uploaded',
        )
        db.session.add(dataset)
        db.session.flush()

        # Simpan DataItem
        bulk = []
        for _, row in df.iterrows():
            bulk.append(DataItem(
                dataset_id = dataset.id,
                teks_asli  = str(row[kolom['teks']]).strip(),
                username   = str(row[kolom['username']]).strip()
                             if kolom['username'] else '-',
                tanggal    = str(row[kolom['tanggal']]).strip()
                             if kolom['tanggal'] else '-',
            ))
        db.session.bulk_save_objects(bulk)
        db.session.commit()

        kolom_info = f"Kolom teks: '{kolom['teks']}'"
        if kolom['username']:
            kolom_info += f", username: '{kolom['username']}'"
        if kolom['tanggal']:
            kolom_info += f", tanggal: '{kolom['tanggal']}'"

        flash(
            f'Dataset berhasil diupload! {len(df):,} data tersimpan. '
            f'({kolom_info})',
            'success'
        )

    except Exception as e:
        db.session.rollback()
        flash(f'Terjadi kesalahan: {str(e)}', 'danger')

    return redirect(url_for('admin.kelola'))


@admin_bp.route('/kelola/tambah', methods=['POST'])
@login_required
def kelola_tambah():
    """
    Tambah satu DataItem secara manual.
    Jika belum ada dataset aktif, buat dataset default otomatis
    supaya admin bisa langsung tambah data tanpa harus upload CSV dulu.
    """
    teks_asli = request.form.get('teks_asli', '').strip()
    username  = request.form.get('username', '-').strip() or '-'
    tanggal   = request.form.get('tanggal', '-').strip() or '-'

    if not teks_asli:
        flash('Teks tidak boleh kosong.', 'danger')
        return redirect(url_for('admin.kelola'))

    dataset = _get_dataset_aktif()

    # Buat dataset default otomatis kalau belum ada
    if not dataset:
        dataset = Dataset(
            nama_file   = 'manual_input.csv',
            topik       = 'Input Manual',
            jumlah_data = 0,
            is_aktif    = True,
            status      = 'uploaded',
        )
        db.session.add(dataset)
        db.session.flush()  # dapatkan ID sebelum commit

    # Cek duplikat
    existing = DataItem.query.filter_by(
        dataset_id=dataset.id, teks_asli=teks_asli
    ).first()
    if existing:
        flash('Teks sudah ada di dataset.', 'warning')
        return redirect(url_for('admin.kelola'))

    db.session.add(DataItem(
        dataset_id=dataset.id,
        teks_asli =teks_asli,
        username  =username,
        tanggal   =tanggal,
    ))
    dataset.jumlah_data += 1

    # Jika dataset sudah melewati tahap tertentu, reset ke uploaded
    if dataset.status != 'uploaded':
        dataset.status = 'uploaded'
        flash(
            'Data berhasil ditambahkan. Status dataset direset ke "uploaded" '
            'karena ada data baru yang belum dipreprocessing.',
            'warning'
        )
    else:
        flash('Data berhasil ditambahkan.', 'success')

    db.session.commit()
    return redirect(url_for('admin.kelola'))


@admin_bp.route('/kelola/edit/<int:item_id>', methods=['POST'])
@login_required
def kelola_edit(item_id):
    """Edit teks asli sebuah DataItem."""
    item      = DataItem.query.get_or_404(item_id)
    teks_baru = request.form.get('teks_asli', '').strip()
    username  = request.form.get('username', '-').strip() or '-'
    tanggal   = request.form.get('tanggal', '-').strip() or '-'

    if not teks_baru:
        flash('Teks tidak boleh kosong.', 'danger')
        return redirect(url_for('admin.kelola'))

    item.teks_asli  = teks_baru
    item.username   = username
    item.tanggal    = tanggal

    # Reset hasil preprocessing dan label karena teks berubah
    item.teks_clean        = None
    item.teks_preprocessed = None
    item.sentimen          = None
    item.confidence        = None

    db.session.commit()
    flash('Data berhasil diperbarui. Jalankan ulang preprocessing.', 'success')
    return redirect(url_for('admin.kelola'))


@admin_bp.route('/kelola/hapus/<int:item_id>', methods=['POST'])
@login_required
def kelola_hapus(item_id):
    """Hapus satu DataItem."""
    item    = DataItem.query.get_or_404(item_id)
    dataset = _get_dataset_aktif()

    db.session.delete(item)
    if dataset and dataset.jumlah_data > 0:
        dataset.jumlah_data -= 1
    db.session.commit()

    flash('Data berhasil dihapus.', 'success')
    return redirect(url_for('admin.kelola'))


@admin_bp.route('/kelola/hapus-semua', methods=['POST'])
@login_required
def kelola_hapus_semua():
    """Hapus seluruh DataItem pada dataset aktif."""
    dataset = _get_dataset_aktif()
    if not dataset:
        flash('Belum ada dataset aktif.', 'danger')
        return redirect(url_for('admin.kelola'))

    try:
        jumlah = DataItem.query.filter_by(dataset_id=dataset.id).delete()
        dataset.jumlah_data = 0
        dataset.status      = 'uploaded'
        ModelMetric.query.filter_by(dataset_id=dataset.id).delete()
        LabelingJob.query.filter_by(dataset_id=dataset.id).delete()
        db.session.commit()
        flash(f'{jumlah:,} data berhasil dihapus.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Gagal menghapus: {str(e)}', 'danger')

    return redirect(url_for('admin.kelola'))


# ─── Preprocessing ────────────────────────────────────────────────────────────

@admin_bp.route('/preprocessing')
@login_required
def preprocessing():
    dataset = _get_dataset_aktif()
    stats   = {}
    items   = None

    page = request.args.get('page', 1, type=int)

    if dataset:
        total = DataItem.query.filter_by(dataset_id=dataset.id).count()
        sudah = _jumlah_preprocessed(dataset.id)
        stats = {
            'total' : total,
            'sudah' : sudah,
            'belum' : total - sudah,
        }

        # Tampilkan semua data dengan pagination per 10
        items = (DataItem.query
                 .filter_by(dataset_id=dataset.id)
                 .order_by(DataItem.id.asc())
                 .paginate(page=page, per_page=10, error_out=False))

    return render_template(
        'admin/preprocessing.html',
        dataset=dataset,
        stats=stats,
        items=items,
    )


def _jumlah_preprocessed(dataset_id):
    """
    Item yang sudah diproses = teks_clean terisi. teks_preprocessed tidak bisa
    dipakai karena tetap kosong untuk komentar yang hanya berisi emoji/simbol.
    """
    return (DataItem.query
            .filter_by(dataset_id=dataset_id)
            .filter(DataItem.teks_clean.isnot(None))
            .count())


@admin_bp.route('/preprocessing/jalankan', methods=['POST'])
@login_required
def preprocessing_jalankan():
    """Kosongkan hasil lama supaya preprocessing dimulai dari awal."""
    dataset = _get_dataset_aktif()
    if not dataset:
        return jsonify({'error': 'Belum ada dataset aktif.'}), 400

    DataItem.query.filter_by(dataset_id=dataset.id).update({
        DataItem.teks_clean       : None,
        DataItem.teks_preprocessed: None,
        DataItem.sentimen         : None,
        DataItem.confidence       : None,
    })
    dataset.status = 'uploaded'
    db.session.commit()
    return jsonify({'ok': True})


@admin_bp.route('/api/preprocessing-proses/<int:dataset_id>', methods=['POST'])
@login_required
def api_preprocessing_proses(dataset_id):
    """Proses data yang belum dipreprocessing selama beberapa detik, lalu lapor progres."""
    dataset = Dataset.query.get_or_404(dataset_id)
    batas   = time.monotonic() + DETIK_PER_REQUEST

    total = DataItem.query.filter_by(dataset_id=dataset_id).count()
    if total == 0:
        return jsonify({'error': 'Dataset kosong.'}), 400

    selesai = False
    while time.monotonic() < batas:
        items = (DataItem.query
                 .filter_by(dataset_id=dataset_id)
                 .filter(DataItem.teks_clean.is_(None))
                 .order_by(DataItem.id)
                 .limit(200).all())
        if not items:
            selesai = True
            break
        for item in items:
            hasil = preprocess_full(item.teks_asli)
            item.teks_clean        = hasil['teks_clean']
            item.teks_preprocessed = hasil['teks_preprocessed'].strip() or None
            item.sentimen          = None
            item.confidence        = None
        db.session.commit()

    if selesai:
        dataset.status = 'preprocessed'
        # Label dan metrik lama tidak berlaku lagi
        LabelingJob.query.filter_by(dataset_id=dataset_id).delete()
        ModelMetric.query.filter_by(dataset_id=dataset_id).delete()
        db.session.commit()

    sudah = total if selesai else _jumlah_preprocessed(dataset_id)
    return jsonify({
        'status': 'selesai' if selesai else 'running',
        'total' : total,
        'sudah' : sudah,
        'pct'   : round(sudah / total * 100, 1),
    })


# ─── Pelabelan IndoBERT ───────────────────────────────────────────────────────

@admin_bp.route('/pelabelan')
@login_required
def pelabelan():
    dataset        = _get_dataset_aktif()
    job            = None
    stats          = {}
    items          = None
    mesin          = mesin_aktif()

    page         = request.args.get('page', 1, type=int)
    filter_label = request.args.get('filter', 'semua')  # semua / positive / neutral / negative / unlabeled

    if dataset:
        job   = LabelingJob.query.filter_by(dataset_id=dataset.id).first()
        total = DataItem.query.filter_by(dataset_id=dataset.id).count()
        siap  = DataItem.query.filter_by(
            dataset_id=dataset.id
        ).filter(DataItem.teks_preprocessed.isnot(None)).count()

        jumlah = hitung_sentimen(dataset.id)
        stats = {
            'total'   : total,
            'siap'    : siap,
            'sudah'   : sum(jumlah.values()),
            **jumlah,
        }

        # Pagination data hasil pelabelan
        query = DataItem.query.filter_by(dataset_id=dataset.id)
        if filter_label == 'positive':
            query = query.filter(DataItem.sentimen == 'positive')
        elif filter_label == 'negative':
            query = query.filter(DataItem.sentimen == 'negative')
        elif filter_label == 'neutral':
            query = query.filter(DataItem.sentimen == 'neutral')
        elif filter_label == 'unlabeled':
            query = query.filter(DataItem.sentimen.is_(None))
        # 'semua' = tidak filter

        items = query.order_by(DataItem.id.asc()).paginate(
            page=page, per_page=10, error_out=False
        )

    return render_template(
        'admin/pelabelan.html',
        dataset=dataset,
        job=job,
        stats=stats,
        items=items,
        filter_label=filter_label,
        mesin=mesin,
    )


def _status_job(job, **tambahan):
    return jsonify({
        'status'       : job.status,
        'total'        : job.total,
        'sudah'        : job.sudah_diproses,
        'pct'          : job.pct,
        'error_message': job.error_message,
        **tambahan,
    })


def _item_siap_label(dataset_id):
    return (DataItem.query
            .filter_by(dataset_id=dataset_id)
            .filter(DataItem.teks_preprocessed.isnot(None)))


@admin_bp.route('/pelabelan/mulai', methods=['POST'])
@login_required
def pelabelan_mulai():
    """
    Tandai pelabelan sebagai berjalan. Dengan ?ulang=1 label lama dihapus dulu;
    tanpa itu, pelabelan melanjutkan item yang belum berlabel.
    """
    dataset = _get_dataset_aktif()
    if not dataset:
        return jsonify({'error': 'Belum ada dataset aktif.'}), 400
    if not dataset.sudah_preprocessed:
        return jsonify({'error': 'Jalankan preprocessing terlebih dahulu.'}), 400
    if not mesin_aktif():
        return jsonify({'error': 'Mesin IndoBERT belum disiapkan di server ini.'}), 400

    if request.args.get('ulang') == '1':
        DataItem.query.filter_by(dataset_id=dataset.id).update({
            DataItem.sentimen  : None,
            DataItem.confidence: None,
        })

    job = LabelingJob.query.filter_by(dataset_id=dataset.id).first()
    if not job:
        job = LabelingJob(dataset_id=dataset.id)
        db.session.add(job)

    siap = _item_siap_label(dataset.id)
    job.status         = 'running'
    job.total          = siap.count()
    job.sudah_diproses = siap.filter(DataItem.sentimen.isnot(None)).count()
    job.error_message  = None
    job.started_at     = datetime.utcnow()
    job.finished_at    = None
    dataset.status     = 'preprocessed'
    db.session.commit()
    return _status_job(job)


@admin_bp.route('/api/pelabelan-proses/<int:dataset_id>', methods=['POST'])
@login_required
def api_pelabelan_proses(dataset_id):
    """Labeli item yang belum berlabel selama beberapa detik, lalu lapor progres."""
    job = LabelingJob.query.filter_by(dataset_id=dataset_id).first()
    if not job:
        return jsonify({'status': 'idle', 'total': 0, 'sudah': 0, 'pct': 0})
    if job.status != 'running':
        return _status_job(job)

    batas = time.monotonic() + DETIK_PER_REQUEST
    sibuk = None

    while time.monotonic() < batas:
        items = (_item_siap_label(dataset_id)
                 .filter(DataItem.sentimen.is_(None))
                 .order_by(DataItem.id)
                 .limit(16).all())
        if not items:
            job.status      = 'selesai'
            job.finished_at = datetime.utcnow()
            db.session.get(Dataset, dataset_id).status = 'labeled'
            break

        try:
            hasil = prediksi_batch([i.teks_preprocessed for i in items])
        except LabelingError as e:
            hasil = [e]

        fatal = None
        for item, h in zip(items, hasil):
            if isinstance(h, LabelingError):
                fatal = h
            elif isinstance(h, LabelingSibuk):
                sibuk = h
            else:
                item.sentimen   = h['sentimen']
                item.confidence = h['confidence']

        if fatal:
            job.status        = 'gagal'
            job.error_message = str(fatal)
            job.finished_at   = datetime.utcnow()
        db.session.commit()
        if fatal or sibuk:
            break

    job.sudah_diproses = (_item_siap_label(dataset_id)
                          .filter(DataItem.sentimen.isnot(None)).count())
    db.session.commit()
    return _status_job(job, sibuk=str(sibuk) if sibuk else None)


@admin_bp.route('/pelabelan/reset-job', methods=['POST'])
@login_required
def pelabelan_reset_job():
    """Hentikan pelabelan. Label yang sudah jadi tetap tersimpan."""
    dataset = _get_dataset_aktif()
    if not dataset:
        return redirect(url_for('admin.pelabelan'))

    job = LabelingJob.query.filter_by(dataset_id=dataset.id).first()
    if job and job.status == 'running':
        job.status        = 'gagal'
        job.error_message = 'Dihentikan oleh admin.'
        job.finished_at   = datetime.utcnow()
        db.session.commit()

    flash('Pelabelan dihentikan. Kamu bisa melanjutkannya kapan saja.', 'warning')
    return redirect(url_for('admin.pelabelan'))


# ─── Training Model (SVM + TF-IDF) ───────────────────────────────────────────

@admin_bp.route('/training')
@login_required
def training():
    dataset = _get_dataset_aktif()
    stats   = {}
    metrik  = None

    if dataset:
        jumlah = hitung_sentimen(dataset.id)
        stats = {
            'total'   : DataItem.query.filter_by(dataset_id=dataset.id).count(),
            'labeled' : sum(jumlah.values()),
            **jumlah,
        }
        metrik = ModelMetric.query.filter_by(dataset_id=dataset.id).first()

    return render_template(
        'admin/training.html',
        dataset=dataset,
        stats=stats,
        metrik=metrik,
    )


@admin_bp.route('/training/jalankan', methods=['POST'])
@login_required
def training_jalankan():
    """Latih model SVM + TF-IDF dari data yang sudah dilabeli IndoBERT."""
    dataset = _get_dataset_aktif()
    if not dataset:
        flash('Belum ada dataset aktif.', 'danger')
        return redirect(url_for('admin.training'))

    if not dataset.sudah_labeled:
        flash('Lakukan pelabelan IndoBERT terlebih dahulu.', 'danger')
        return redirect(url_for('admin.training'))

    # Ambil data berlabel saja
    items = (DataItem.query
             .filter_by(dataset_id=dataset.id)
             .filter(DataItem.sentimen.isnot(None))
             .filter(DataItem.teks_preprocessed.isnot(None))
             .all())

    if len(items) < 10:
        flash(
            f'Data berlabel terlalu sedikit ({len(items)} data). '
            f'Minimal 10 data untuk training.',
            'danger'
        )
        return redirect(url_for('admin.training'))

    import pandas as pd
    df = pd.DataFrame([{
        'full_text': i.teks_preprocessed,
        'sentimen' : i.sentimen,
    } for i in items])

    # Cek distribusi kelas
    counts = df['sentimen'].value_counts()
    if counts.min() < 2:
        flash(
            'Setiap kelas sentimen harus memiliki minimal 2 data. '
            f'Distribusi saat ini: {counts.to_dict()}',
            'danger'
        )
        return redirect(url_for('admin.training'))

    try:
        hasil = train_model(df)

        # Hapus metrik lama, simpan yang baru
        ModelMetric.query.filter_by(dataset_id=dataset.id).delete()
        db.session.add(ModelMetric(
            dataset_id    = dataset.id,
            akurasi       = hasil['akurasi'],
            precision     = hasil['precision'],
            recall        = hasil['recall'],
            f1            = hasil['f1'],
            report_json   = hasil['report_json'],
            confusion_json= hasil['confusion_json'],
        ))

        # Simpan model ke database; cukup versi terbaru saja
        baru = ModelTersimpan(
            model      = hasil['model_bytes'],
            vectorizer = hasil['vectorizer_bytes'],
        )
        db.session.add(baru)
        db.session.flush()
        ModelTersimpan.query.filter(ModelTersimpan.id != baru.id).delete()

        dataset.status      = 'trained'
        dataset.jumlah_data = len(df)
        db.session.commit()

        flash(
            f'Training selesai! Akurasi: {hasil["akurasi"]}% | '
            f'F1-Score: {hasil["f1"]}%',
            'success'
        )

    except Exception as e:
        db.session.rollback()
        flash(f'Training gagal: {str(e)}', 'danger')

    return redirect(url_for('admin.training'))


# ─── Evaluasi Model ───────────────────────────────────────────────────────────

@admin_bp.route('/evaluasi')
@login_required
def evaluasi():
    dataset   = _get_dataset_aktif()
    metrik    = None
    report    = None
    confusion = None

    if dataset:
        metrik = ModelMetric.query.filter_by(dataset_id=dataset.id).first()
        if metrik:
            report    = json.loads(metrik.report_json)    if metrik.report_json    else None
            confusion = json.loads(metrik.confusion_json) if metrik.confusion_json else None

    return render_template(
        'admin/evaluasi.html',
        dataset=dataset,
        metrik=metrik,
        report=report,
        confusion=confusion,
    )


# ─── Apify Settings ───────────────────────────────────────────────────────────

@admin_bp.route('/apify-settings', methods=['GET', 'POST'])
@login_required
def apify_settings():
    if request.method == 'POST':
        token_baru = request.form.get('api_token', '').strip()
        if not token_baru:
            flash('Token tidak boleh kosong.', 'danger')
            return redirect(url_for('admin.apify_settings'))

        ApifySetting.query.update({ApifySetting.is_aktif: False})
        setting = ApifySetting(is_aktif=True)
        setting.set_token(token_baru)
        db.session.add(setting)
        db.session.commit()

        try:
            tiktok_apify.cek_saldo()
            flash('Token Apify berhasil diperbarui dan tervalidasi.', 'success')
        except Exception as e:
            flash(
                f'Token tersimpan, tetapi validasi saldo gagal: {str(e)}. '
                f'Periksa kembali token.',
                'warning'
            )
        return redirect(url_for('admin.apify_settings'))

    setting = ApifySetting.get_aktif()
    return render_template('admin/apify_settings.html', setting=setting)


@admin_bp.route('/apify-settings/cek-saldo', methods=['POST'])
@login_required
def apify_cek_saldo():
    try:
        tiktok_apify.cek_saldo()
        flash('Saldo Apify berhasil diperbarui.', 'success')
    except ApifyNotConfigured:
        flash('Token Apify belum diset.', 'danger')
    except Exception as e:
        flash(f'Gagal mengecek saldo: {str(e)}', 'danger')

    return redirect(url_for('admin.apify_settings'))
