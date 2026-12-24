import os
import ssl

from sqlalchemy.engine import URL, make_url

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Saat dijalankan di laptop, baca file .env bila python-dotenv terpasang.
# Di Vercel nilainya datang dari menu Environment Variables.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, '.env'))
except ImportError:
    pass

DI_VERCEL          = bool(os.environ.get('VERCEL'))
SECRET_KEY_DEFAULT = 'ganti-dengan-secret-key-aman'
_HOST_LOKAL        = {'localhost', '127.0.0.1', '::1', None, ''}


def mysql_dari_env() -> URL:
    """Gaya lama: MYSQL_HOST, MYSQL_USER, dst. Default-nya MySQL lokal (XAMPP)."""
    return URL.create(
        'mysql+pymysql',
        username=os.environ.get('MYSQL_USER', 'root'),
        password=os.environ.get('MYSQL_PASSWORD', ''),
        host=os.environ.get('MYSQL_HOST', 'localhost'),
        port=int(os.environ.get('MYSQL_PORT', 3306)),
        database=os.environ.get('MYSQL_DB', 'sentimen_jalan_bone'),
    )


def siapkan_url(teks: str = None) -> URL:
    """
    Ubah DATABASE_URL (mysql:// atau postgres://) menjadi URL SQLAlchemy.
    Tanpa argumen: pakai DATABASE_URL, lalu POSTGRES_URL, lalu MYSQL_*.
    """
    teks = teks or os.environ.get('DATABASE_URL') or os.environ.get('POSTGRES_URL')
    if not teks:
        return mysql_dari_env()

    url   = make_url(teks.strip())
    jenis = url.drivername.split('+')[0]

    if jenis in ('postgres', 'postgresql'):
        return url.set(drivername='postgresql+psycopg2')
    if jenis in ('mysql', 'mariadb'):
        # Parameter seperti ?ssl-mode=REQUIRED tidak dikenal PyMySQL.
        # Pengaturan SSL ditangani di opsi_engine().
        return url.set(drivername='mysql+pymysql', query={})
    return url


def opsi_engine(url: URL) -> dict:
    """Opsi koneksi: cek koneksi mati, pool kecil, dan SSL untuk MySQL cloud."""
    jenis = url.get_backend_name()
    if jenis not in ('mysql', 'postgresql'):
        return {}

    opsi = {
        'pool_pre_ping': True,   # koneksi bisa mati saat function di-pause
        'pool_recycle' : 280,
        'pool_size'    : 3,
        'max_overflow' : 5,
        'connect_args' : {'connect_timeout': 10},
    }

    if jenis == 'postgresql':
        opsi['executemany_mode'] = 'values_plus_batch'

    elif url.host not in _HOST_LOKAL and os.environ.get('DB_SSL', 'on').lower() != 'off':
        # MySQL cloud (TiDB, Aiven, dll.) mewajibkan SSL. DB_SSL_CA = isi
        # sertifikat CA (teks PEM), hanya perlu bila penyedia memakai CA sendiri.
        ca = os.environ.get('DB_SSL_CA', '').replace('\\n', '\n').strip()
        if ca:
            konteks = ssl.create_default_context(cadata=ca)
        else:
            import certifi
            konteks = ssl.create_default_context(cafile=certifi.where())
        opsi['connect_args']['ssl'] = konteks

    return opsi


def _cek_konfigurasi() -> list:
    """Environment variable wajib yang belum diisi (hanya dicek di Vercel)."""
    if not DI_VERCEL:
        return []
    kurang = []
    if os.environ.get('SECRET_KEY', SECRET_KEY_DEFAULT) == SECRET_KEY_DEFAULT:
        kurang.append('SECRET_KEY')
    if not any(os.environ.get(k) for k in ('DATABASE_URL', 'POSTGRES_URL', 'MYSQL_HOST')):
        kurang.append('DATABASE_URL')
    return kurang


class Config:
    SECRET_KEY         = os.environ.get('SECRET_KEY', SECRET_KEY_DEFAULT)
    KONFIGURASI_KURANG = _cek_konfigurasi()

    SESSION_COOKIE_SAMESITE = 'Lax'
    SESSION_COOKIE_SECURE   = DI_VERCEL   # Vercel selalu HTTPS

    # Database
    SQLALCHEMY_DATABASE_URI        = siapkan_url()
    SQLALCHEMY_ENGINE_OPTIONS      = opsi_engine(SQLALCHEMY_DATABASE_URI)
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Admin pertama, dibuat otomatis bila tabel admin masih kosong
    ADMIN_USERNAME = os.environ.get('ADMIN_USERNAME', '').strip()
    ADMIN_PASSWORD = os.environ.get('ADMIN_PASSWORD', '')

    # Upload. Vercel menolak request di atas 4,5 MB.
    ALLOWED_EXTENSIONS = {'csv'}
    MAX_UPLOAD_MB      = 4 if DI_VERCEL else 16
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024

    # Pelabelan IndoBERT lewat Hugging Face
    HF_TOKEN   = os.environ.get('HF_TOKEN', '').strip()
    HF_API_URL = os.environ.get('HF_API_URL', '').strip()

    # Model bawaan. Hasil training baru disimpan di database.
    MODEL_FOLDER    = os.path.join(BASE_DIR, 'model')
    MODEL_PATH      = os.path.join(MODEL_FOLDER, 'svm_model.pkl')
    VECTORIZER_PATH = os.path.join(MODEL_FOLDER, 'tfidf_vectorizer.pkl')
