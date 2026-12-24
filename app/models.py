from app import db, login_manager
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from cryptography.fernet import Fernet
from sqlalchemy.dialects.mysql import LONGBLOB
from flask import current_app


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(Admin, int(user_id))


# ─── Admin ────────────────────────────────────────────────────────────────────

class Admin(UserMixin, db.Model):
    __tablename__ = 'admin'

    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<Admin {self.username}>'


# ─── Dataset ──────────────────────────────────────────────────────────────────

class Dataset(db.Model):
    """
    Satu baris = satu dataset CSV yang diupload admin.

    Status alur (wajib berurutan):
        'uploaded'      → CSV mentah berhasil diupload & disimpan ke DataItem
        'preprocessed'  → semua DataItem sudah melewati cleaning + normalisasi
                          + stopword removal, hasilnya di kolom teks_preprocessed
        'labeled'       → semua DataItem sudah dilabeli IndoBERT,
                          hasilnya di kolom sentimen
        'trained'       → model SVM sudah dilatih dari dataset ini,
                          metrik tersimpan di ModelMetric
    """
    __tablename__ = 'dataset'

    id              = db.Column(db.Integer, primary_key=True)
    nama_file       = db.Column(db.String(255), nullable=False)
    topik           = db.Column(db.String(255), nullable=False)
    jumlah_data     = db.Column(db.Integer, default=0)
    tanggal_upload  = db.Column(db.DateTime, default=datetime.utcnow)
    is_aktif        = db.Column(db.Boolean, default=False)

    # Status pipeline — berurutan wajib
    status = db.Column(
        db.Enum('uploaded', 'preprocessed', 'labeled', 'trained',
                name='dataset_status'),
        nullable=False,
        default='uploaded'
    )

    # Relasi
    items   = db.relationship('DataItem',    backref='dataset', lazy=True,
                               cascade='all, delete-orphan')
    metrik  = db.relationship('ModelMetric', backref='dataset', uselist=False,
                               cascade='all, delete-orphan')
    job     = db.relationship('LabelingJob', backref='dataset', uselist=False,
                               cascade='all, delete-orphan')

    # ── Helper status ──────────────────────────────────────────────────────────

    @property
    def sudah_preprocessed(self):
        return self.status in ('preprocessed', 'labeled', 'trained')

    @property
    def sudah_labeled(self):
        return self.status in ('labeled', 'trained')

    @property
    def sudah_trained(self):
        return self.status == 'trained'

    @property
    def label_status(self):
        """Label status dalam Bahasa Indonesia untuk ditampilkan di UI."""
        return {
            'uploaded'    : 'Menunggu Preprocessing',
            'preprocessed': 'Siap Dilabeli',
            'labeled'     : 'Siap Training',
            'trained'     : 'Model Aktif',
        }.get(self.status, self.status)

    @property
    def color_status(self):
        """Warna badge Tailwind sesuai status."""
        return {
            'uploaded'    : 'warning',
            'preprocessed': 'blue-light',
            'labeled'     : 'brand',
            'trained'     : 'success',
        }.get(self.status, 'gray')

    def __repr__(self):
        return f'<Dataset {self.nama_file} [{self.status}]>'


# ─── DataItem ─────────────────────────────────────────────────────────────────

class DataItem(db.Model):
    """
    Satu baris = satu komentar/tweet dari dataset CSV.

    Kolom teks menyimpan hasil setiap tahap preprocessing secara terpisah
    supaya admin bisa melihat perubahan di setiap tahap (ASLI vs PREPROCESSED).

    teks_asli         → teks mentah persis dari CSV
    teks_clean        → setelah cleaning (hapus mention, URL, RT, hashtag,
                        karakter non-alfanumerik, lowercase)
    teks_preprocessed → setelah cleaning + normalisasi slang + stopword removal
                        — inilah teks yang dipakai untuk IndoBERT & TF-IDF
    sentimen          → hasil pelabelan IndoBERT: positive / neutral / negative
    confidence        → skor keyakinan IndoBERT (0.0 – 1.0)
    """
    __tablename__ = 'data_item'

    id                = db.Column(db.Integer, primary_key=True)
    dataset_id        = db.Column(db.Integer, db.ForeignKey('dataset.id'),
                                  nullable=False)

    # Kolom dari CSV mentah
    teks_asli         = db.Column(db.Text, nullable=False)
    username          = db.Column(db.String(255), nullable=True, default='-')
    tanggal           = db.Column(db.String(100), nullable=True, default='-')

    # Hasil tiap tahap preprocessing
    teks_clean        = db.Column(db.Text, nullable=True)   # setelah cleaning
    teks_preprocessed = db.Column(db.Text, nullable=True)   # setelah normalisasi+stopword

    # Hasil pelabelan IndoBERT
    sentimen          = db.Column(db.String(20), nullable=True)  # positive/neutral/negative
    confidence        = db.Column(db.Float, nullable=True)       # skor IndoBERT

    def __repr__(self):
        return f'<DataItem {self.id} [{self.sentimen or "unlabeled"}]>'


# ─── LabelingJob ──────────────────────────────────────────────────────────────

class LabelingJob(db.Model):
    """
    Melacak progres pelabelan IndoBERT.

    Satu dataset hanya punya satu LabelingJob (uselist=False di relasi).
    Dibuat saat user klik "Mulai Pelabelan" dan diupdate setiap potongan data
    selesai dilabeli. Potongan demi potongan diminta oleh halaman Pelabelan
    lewat POST /admin/api/pelabelan-proses/<dataset_id>.
    """
    __tablename__ = 'labeling_job'

    id              = db.Column(db.Integer, primary_key=True)
    dataset_id      = db.Column(db.Integer, db.ForeignKey('dataset.id'),
                                nullable=False, unique=True)

    status          = db.Column(
        db.Enum('idle', 'running', 'selesai', 'gagal', name='job_status'),
        nullable=False,
        default='idle'
    )

    total           = db.Column(db.Integer, default=0)    # total item yg akan dilabeli
    sudah_diproses  = db.Column(db.Integer, default=0)    # sudah selesai dilabeli

    error_message   = db.Column(db.Text, nullable=True)

    started_at      = db.Column(db.DateTime, nullable=True)
    finished_at     = db.Column(db.DateTime, nullable=True)

    @property
    def pct(self):
        """Persentase progres (0–100)."""
        if not self.total or self.total == 0:
            return 0
        return round(self.sudah_diproses / self.total * 100, 1)

    @property
    def is_running(self):
        return self.status == 'running'

    def __repr__(self):
        return (f'<LabelingJob dataset_id={self.dataset_id} '
                f'status={self.status} {self.sudah_diproses}/{self.total}>')


# ─── ModelMetric ──────────────────────────────────────────────────────────────

class ModelMetric(db.Model):
    """Hasil evaluasi model SVM setelah training."""
    __tablename__ = 'model_metric'

    id             = db.Column(db.Integer, primary_key=True)
    dataset_id     = db.Column(db.Integer, db.ForeignKey('dataset.id'),
                                nullable=False)
    akurasi        = db.Column(db.Float, nullable=False)
    precision      = db.Column(db.Float, nullable=False)
    recall         = db.Column(db.Float, nullable=False)
    f1             = db.Column(db.Float, nullable=False)
    report_json    = db.Column(db.Text, nullable=True)
    confusion_json = db.Column(db.Text, nullable=True)
    tanggal_train  = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<ModelMetric dataset_id={self.dataset_id} akurasi={self.akurasi}>'


# ─── ModelTersimpan ───────────────────────────────────────────────────────────

class ModelTersimpan(db.Model):
    """
    Model SVM + TF-IDF hasil training dari panel admin (format joblib).
    Disimpan di database karena disk di Vercel tidak permanen. Hanya baris
    terbaru yang dipakai; bila kosong, dipakai model bawaan di folder model/.
    """
    __tablename__ = 'model_tersimpan'

    _BLOB = db.LargeBinary().with_variant(LONGBLOB(), 'mysql')

    id         = db.Column(db.Integer, primary_key=True)
    model      = db.Column(_BLOB, nullable=False)
    vectorizer = db.Column(_BLOB, nullable=False)
    dibuat     = db.Column(db.DateTime, default=datetime.utcnow)


# ─── ApifySetting ─────────────────────────────────────────────────────────────

class ApifySetting(db.Model):
    """
    Menyimpan konfigurasi Apify (API token) secara dinamis.
    Token disimpan terenkripsi menggunakan SECRET_KEY aplikasi.
    """
    __tablename__ = 'apify_setting'

    id               = db.Column(db.Integer, primary_key=True)
    api_token_enc    = db.Column(db.LargeBinary, nullable=False)
    is_aktif         = db.Column(db.Boolean, default=True)
    last_checked     = db.Column(db.DateTime, nullable=True)
    last_usage_usd   = db.Column(db.Float, nullable=True)
    last_limit_usd   = db.Column(db.Float, nullable=True)
    last_check_error = db.Column(db.String(255), nullable=True)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at       = db.Column(db.DateTime, default=datetime.utcnow,
                                  onupdate=datetime.utcnow)

    @staticmethod
    def _get_fernet():
        import base64, hashlib
        raw_key    = current_app.config['SECRET_KEY'].encode('utf-8')
        digest     = hashlib.sha256(raw_key).digest()
        fernet_key = base64.urlsafe_b64encode(digest)
        return Fernet(fernet_key)

    def set_token(self, plain_token: str):
        self.api_token_enc = self._get_fernet().encrypt(plain_token.encode('utf-8'))

    def get_token(self) -> str:
        return self._get_fernet().decrypt(self.api_token_enc).decode('utf-8')

    @classmethod
    def get_aktif(cls):
        return cls.query.filter_by(is_aktif=True).order_by(cls.updated_at.desc()).first()

    @property
    def saldo_pct_terpakai(self):
        if not self.last_limit_usd or self.last_limit_usd <= 0:
            return None
        if self.last_usage_usd is None:
            return None
        return round((self.last_usage_usd / self.last_limit_usd) * 100, 1)

    @property
    def status_saldo(self):
        pct = self.saldo_pct_terpakai
        if pct is None:
            return 'unknown'
        if pct >= 95:
            return 'kritis'
        if pct >= 80:
            return 'menipis'
        return 'aman'

    def __repr__(self):
        return f'<ApifySetting id={self.id} aktif={self.is_aktif}>'


# ─── CrawlVideo ───────────────────────────────────────────────────────────────

class CrawlVideo(db.Model):
    """Satu baris = satu video TikTok yang pernah di-crawl."""
    __tablename__ = 'crawl_video'

    id               = db.Column(db.Integer, primary_key=True)
    submitted_url    = db.Column(db.String(500), nullable=False,
                                  unique=True, index=True)
    video_web_url    = db.Column(db.String(500), nullable=True)
    status           = db.Column(db.String(20), nullable=False,
                                  default='crawling')
    error_message    = db.Column(db.String(255), nullable=True)
    apify_run_id     = db.Column(db.String(100), nullable=True)
    apify_dataset_id = db.Column(db.String(100), nullable=True)
    jumlah_komentar  = db.Column(db.Integer, default=0)
    jumlah_positif   = db.Column(db.Integer, default=0)
    jumlah_negatif   = db.Column(db.Integer, default=0)
    jumlah_netral    = db.Column(db.Integer, default=0)
    dianalisis       = db.Column(db.Boolean, default=False)
    waktu_crawl      = db.Column(db.DateTime, default=datetime.utcnow)
    waktu_dianalisis = db.Column(db.DateTime, nullable=True)

    komentar = db.relationship('CrawlComment', backref='video', lazy=True,
                                cascade='all, delete-orphan')

    @property
    def total_dianalisis(self):
        return self.jumlah_positif + self.jumlah_negatif + self.jumlah_netral

    @property
    def pct_positif(self):
        t = self.total_dianalisis
        return round(self.jumlah_positif / t * 100, 1) if t else 0.0

    @property
    def pct_negatif(self):
        t = self.total_dianalisis
        return round(self.jumlah_negatif / t * 100, 1) if t else 0.0

    @property
    def pct_netral(self):
        t = self.total_dianalisis
        return round(self.jumlah_netral / t * 100, 1) if t else 0.0

    def __repr__(self):
        return f'<CrawlVideo id={self.id} status={self.status}>'


# ─── CrawlComment ─────────────────────────────────────────────────────────────

class CrawlComment(db.Model):
    """Satu baris = satu komentar TikTok hasil crawl."""
    __tablename__ = 'crawl_comment'

    id               = db.Column(db.Integer, primary_key=True)
    video_id         = db.Column(db.Integer, db.ForeignKey('crawl_video.id'),
                                  nullable=False)
    cid              = db.Column(db.String(50), nullable=False, index=True)
    full_text        = db.Column(db.Text, nullable=False)
    teks_normalisasi = db.Column(db.Text, nullable=True)
    unique_id        = db.Column(db.String(100), nullable=True)
    digg_count       = db.Column(db.Integer, default=0)
    create_time_iso  = db.Column(db.String(50), nullable=True)
    sentimen         = db.Column(db.String(20), nullable=True)
    confidence       = db.Column(db.Float, nullable=True)

    __table_args__ = (
        db.UniqueConstraint('video_id', 'cid', name='uq_video_comment_cid'),
    )

    def __repr__(self):
        return f'<CrawlComment id={self.id} sentimen={self.sentimen}>'