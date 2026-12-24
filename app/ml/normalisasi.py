# app/ml/normalisasi.py
# Preprocessing pipeline — dipakai di tahap Preprocessing (admin)
# dan saat prediksi real-time (predictor.py)

import re

# ─── Kamus Slang ──────────────────────────────────────────────────────────────
# Disesuaikan dengan dataset sentimen jalan rusak Kabupaten Bone

kamus_slang = {

    # ── SINGKATAN UMUM ────────────────────────────────────────────────────────
    'jln'       : 'jalan',
    'jl'        : 'jalan',
    'jlnnya'    : 'jalannya',
    'jlnx'      : 'jalannya',
    'pk'        : 'pak',
    'bpk'       : 'bapak',
    'bp'        : 'bapak',
    'pgn'       : 'pengen',
    'kpn'       : 'kapan',
    'kapang'    : 'kapan',
    'kpng'      : 'kapan',
    'skrg'      : 'sekarang',
    'skrng'     : 'sekarang',
    'skg'       : 'sekarang',
    'sdh'       : 'sudah',
    'udh'       : 'sudah',
    'udah'      : 'sudah',
    'dah'       : 'sudah',
    'sdah'      : 'sudah',
    'blm'       : 'belum',
    'blum'      : 'belum',
    'krn'       : 'karena',
    'karna'     : 'karena',
    'krna'      : 'karena',
    'soalnya'   : 'karena',
    'bxk'       : 'banyak',
    'bnyk'      : 'banyak',
    'bnyak'     : 'banyak',
    'bnyj'      : 'banyak',
    'banyj'     : 'banyak',
    'skli'      : 'sekali',
    'sekli'     : 'sekali',
    'skaliji'   : 'sekali',
    'bgmn'      : 'bagaimana',
    'bgimn'     : 'bagaimana',
    'bgimana'   : 'bagaimana',
    'gimana'    : 'bagaimana',
    'gmn'       : 'bagaimana',
    'tdk'       : 'tidak',
    'gak'       : 'tidak',
    'gk'        : 'tidak',
    'ga'        : 'tidak',
    'nda'       : 'tidak',
    'nd'        : 'tidak',
    'ndak'      : 'tidak',
    'nggak'     : 'tidak',
    'ngga'      : 'tidak',
    'tak'       : 'tidak',
    'pernapi'   : 'tidak pernah',
    'perna'     : 'tidak pernah',
    'tpi'       : 'tapi',
    'tp'        : 'tapi',
    'tetapi'    : 'tapi',
    'utk'       : 'untuk',
    'tuk'       : 'untuk',
    'buat'      : 'untuk',
    'bwt'       : 'untuk',
    'dg'        : 'dengan',
    'dgn'       : 'dengan',
    'sm'        : 'sama',
    'ama'       : 'sama',
    'dr'        : 'dari',
    'dri'       : 'dari',
    'pd'        : 'pada',
    'jg'        : 'juga',
    'jga'       : 'juga',
    'aja'       : 'saja',
    'aj'        : 'saja',
    'doang'     : 'saja',
    'doank'     : 'saja',
    'klo'       : 'kalau',
    'klu'       : 'kalau',
    'kl'        : 'kalau',
    'klau'      : 'kalau',
    'emg'       : 'memang',
    'emang'     : 'memang',
    'mmg'       : 'memang',
    'pdhl'      : 'padahal',
    'lbh'       : 'lebih',
    'lbih'      : 'lebih',
    'hrs'       : 'harus',
    'hrus'      : 'harus',
    'msh'       : 'masih',
    'masi'      : 'masih',
    'msih'      : 'masih',
    'smp'       : 'sampai',
    'smpe'      : 'sampai',
    'smpai'     : 'sampai',
    'sampe'     : 'sampai',
    'spya'      : 'supaya',
    'spy'       : 'supaya',
    'biar'      : 'supaya',
    'agar'      : 'supaya',
    'mw'        : 'mau',
    'mo'        : 'mau',
    'yg'        : 'yang',
    'yng'       : 'yang',
    'sy'        : 'saya',
    'aq'        : 'saya',
    'ak'        : 'saya',
    'sya'       : 'saya',
    'km'        : 'kamu',
    'kmu'       : 'kamu',
    'kt'        : 'kita',
    'dy'        : 'dia',
    'mrk'       : 'mereka',
    'thn'       : 'tahun',
    'bln'       : 'bulan',
    'hr'        : 'hari',
    'sll'       : 'selalu',
    'sllu'      : 'selalu',
    'nnti'      : 'nanti',
    'nnt'       : 'nanti',
    'slh'       : 'salah',
    'mnta'      : 'minta',
    'mnt'       : 'minta',
    'req'       : 'minta',
    'izin'      : 'mohon izin',
    'tabe'      : 'permisi',
    'tabee'     : 'permisi',
    'tbe'       : 'permisi',
    'puang'     : 'bapak',
    'pg'        : 'bapak',
    'pung'      : 'bapak',
    'fuang'     : 'bapak',
    'petta'     : 'bapak',
    'maraja'    : 'bapak',
    'puangku'   : 'bapak saya',
    'bupatiku'  : 'bupati saya',
    'wabup'     : 'wakil bupati',
    'bup'       : 'bupati',
    'pemda'     : 'pemerintah daerah',
    'pemkab'    : 'pemerintah kabupaten',
    'pemkot'    : 'pemerintah kota',
    'pemprov'   : 'pemerintah provinsi',
    'apbd'      : 'anggaran daerah',
    'apbn'      : 'anggaran negara',
    'sda'       : 'sudah',
    'sdmi'      : 'sudah',

    # ── KONDISI JALAN ─────────────────────────────────────────────────────────
    'berlubang2'  : 'berlubang berlubang',
    'lubang2'     : 'lubang lubang',
    'bolong2'     : 'bolong bolong',
    'tempel2'     : 'tambal tambal',
    'stega'       : 'setengah',
    'stengah'     : 'setengah',
    'ancur'       : 'hancur',
    'prah'        : 'parah',
    'parahhh'     : 'parah',
    'parahh'      : 'parah',
    'jelek'       : 'buruk',
    'jelk'        : 'buruk',
    'jlek'        : 'buruk',
    'jelekk'      : 'buruk',
    'jellek'      : 'buruk',
    'jelekkk'     : 'buruk',
    'jeleknya'    : 'buruknya',
    'mulus'       : 'bagus',
    'mulusmi'     : 'sudah bagus',
    'mulsmi'      : 'sudah bagus',
    'bagusmi'     : 'sudah bagus',
    'bolong'      : 'berlubang',
    'lobang'      : 'lubang',
    'lumbang'     : 'lubang',
    'berlumbang'  : 'berlubang',
    'asplnya'     : 'aspalnya',
    'asplanya'    : 'aspalnya',
    'tempel'      : 'tambal',
    'ditempel'    : 'ditambal',
    'pengerasan'  : 'pengerasan jalan',
    'cor'         : 'pengecoran',
    'berdebuuu'   : 'berdebu',
    'berdebuu'    : 'berdebu',
    'genangan'    : 'genangan air',
    'rusakh'      : 'rusak',
    'ruskaparah'  : 'rusak parah',

    # ── EKSPRESI KELUHAN ──────────────────────────────────────────────────────
    'kasian'    : 'kasihan',
    'kasiang'   : 'kasihan',
    'kasinah'   : 'kasihan',
    'ksian'     : 'kasihan',
    'kesian'    : 'kasihan',
    'kodong'    : 'kasihan',
    'mirs'      : 'miris',
    'mirissss'  : 'miris',
    'kcewa'     : 'kecewa',
    'kesel'     : 'kesal',
    'capek'     : 'lelah',
    'cape'      : 'lelah',
    'bosen'     : 'bosan',
    'siri'      : 'malu',
    'sirik'     : 'malu',
    'kcelakaan' : 'kecelakaan',
    'komplain'  : 'keluhan',
    'demo'      : 'protes',
    'php'       : 'janji palsu',
    'janjix'    : 'janjinya',
    'janjii'    : 'janji',
    'omdo'      : 'omong doang',
    'bullshit'  : 'bohong',
    'hoax'      : 'bohong',
    'mangkrak'  : 'terbengkalai',

    # ── EKSPRESI POSITIF / PUJIAN ─────────────────────────────────────────────
    'mantap'    : 'bagus',
    'mantul'    : 'bagus',
    'mantapp'   : 'bagus',
    'mantappp'  : 'bagus',
    'mantapji'  : 'bagus',
    'mntap'     : 'bagus',
    'mntappppp' : 'bagus',
    'keren'     : 'bagus',
    'kerenn'    : 'bagus',
    'kerennn'   : 'bagus',
    'kereeen'   : 'bagus',
    'baguss'    : 'bagus',
    'bagusss'   : 'bagus',
    'luarbiasa' : 'luar biasa',
    'kece'      : 'bagus',
    'top'       : 'bagus',
    'jos'       : 'bagus',
    'gass'      : 'semangat',
    'gasss'     : 'semangat',
    'gaskan'    : 'semangat',
    'gaskannn'  : 'semangat',
    'gaspol'    : 'semangat',
    'menyala'   : 'bagus',
    'alhamdulilah' : 'alhamdulillah',
    'alhmdulilah'  : 'alhamdulillah',
    'alhamdullah'  : 'alhamdulillah',
    'masyaallah'   : 'masya allah',
    'masyallah'    : 'masya allah',
    'mashaallah'   : 'masya allah',
    'masya'        : 'masya allah',
    'insyaallah'   : 'insya allah',
    'insyallah'    : 'insya allah',
    'aamiin'       : 'amin',
    'aamin'        : 'amin',
    'aminn'        : 'amin',

    # ── EKSPRESI NEGATIF / KRITIK ─────────────────────────────────────────────
    'bobrok'    : 'buruk',
    'busuk'     : 'buruk',
    'brengsek'  : 'buruk',
    'parahnya'  : 'buruknya',
    'hancurnya' : 'buruknya',
    'ancurnya'  : 'buruknya',
    'ngapain'   : 'apa yang dilakukan',
    'ngapainaja': 'apa yang dilakukan',
    'siasia'    : 'sia sia',
    'sia2'      : 'sia sia',
    'mubazir'   : 'sia sia',
    'abal'      : 'buruk',
    'abal2'     : 'buruk',
    'tipiss'    : 'tipis',
    'tempelan'  : 'tambalan',
    'korup'     : 'korupsi',
    'dikorupsi' : 'korupsi',
    'maling'    : 'pencuri',
    'duit'      : 'uang',
    'duwit'     : 'uang',
    'anggrn'    : 'anggaran',

    # ── SINGKATAN KHUSUS BONE / LOKAL ─────────────────────────────────────────
    'bonsel'    : 'bone selatan',
    'bonut'     : 'bone utara',
    'kec'       : 'kecamatan',
    'kab'       : 'kabupaten',
    'kel'       : 'kelurahan',
    'poros'     : 'jalan poros',
    'lorong'    : 'gang',
    'lrng'      : 'gang',
    'pelosok'   : 'pedesaan',
    'btn'       : 'perumahan',
    'perumnas'  : 'perumahan nasional',
    'mksr'      : 'makassar',
    'mks'       : 'makassar',
    'mksar'     : 'makassar',

    # ── KATA BERULANG / INFORMAL ──────────────────────────────────────────────
    'jalan2'    : 'jalan jalan',
    'desa2'     : 'desa desa',
    'lama2'     : 'lama lama',
    'tahun2'    : 'tahun tahun',
    'bertahun2' : 'bertahun tahun',
    'lobang2'   : 'lubang lubang',
    'lubang2'   : 'lubang lubang',
    'stengah2'  : 'setengah setengah',
    'berulang2' : 'berulang ulang',
    'rusak2'    : 'rusak rusak',
    'maju2'     : 'maju maju',
    'hancur2'   : 'hancur hancur',
    'tambal2'   : 'tambal tambal',
    'janji2'    : 'janji janji',
    'berbatu2'  : 'berbatu batu',
    'batu2'     : 'batu batu',

    # ── SINGKATAN UMUM TAMBAHAN ───────────────────────────────────────────────
    'bgt'       : 'banget',
    'bngt'      : 'banget',
    'poll'      : 'banget',
    'pol'       : 'banget',
    'bener'     : 'benar',
    'bner'      : 'benar',
    'bnr'       : 'benar',
    'liat'      : 'lihat',
    'lht'       : 'lihat',
    'cek'       : 'periksa',
    'nyoba'     : 'coba',
    'cb'        : 'coba',
    'pake'      : 'pakai',
    'dipake'    : 'dipakai',
    'bikin'     : 'membuat',
    'bkin'      : 'membuat',
    'bakal'     : 'akan',
    'bakalan'   : 'akan',
    'abis'      : 'habis',
    'abs'       : 'habis',
    'nunggu'    : 'menunggu',
    'tunggu'    : 'menunggu',
    'nyari'     : 'mencari',
    'ketemu'    : 'bertemu',
    'cuma'      : 'hanya',
    'cm'        : 'hanya',
    'hny'       : 'hanya',
    'wkwk'      : 'haha',
    'wkwkwk'    : 'haha',
    'hehe'      : 'haha',
    'hihi'      : 'haha',
    'hahahaha'  : 'haha',
    'anjyy'     : 'astaga',
    'anjay'     : 'astaga',
    'anjir'     : 'astaga',
    'bahh'      : 'astaga',
    'gilak'     : 'gila',
    'gilaa'     : 'gila',
}


# ─── Tahap 1: Cleaning ────────────────────────────────────────────────────────

def clean_text(teks: str) -> str:
    """
    Cleaning teks mentah — TAHAP PERTAMA preprocessing.

    Langkah (sesuai notebook Colab):
    1. Lowercase
    2. Hapus mention (@username)
    3. Hapus hashtag (#hashtag)
    4. Hapus RT
    5. Hapus URL (http/https)
    6. Hapus karakter selain huruf, angka, dan spasi
    7. Rapikan spasi berlebih

    Parameter:
        teks (str): teks mentah dari CSV
    Return:
        str: teks bersih siap dinormalisasi
    """
    teks = str(teks).lower()
    teks = re.sub(r'@[A-Za-z0-9_]+', ' ', teks)      # hapus mention
    teks = re.sub(r'#\w+', ' ', teks)                  # hapus hashtag
    teks = re.sub(r'RT[\s]+', ' ', teks)               # hapus RT
    teks = re.sub(r'https?://\S+', ' ', teks)          # hapus URL
    teks = re.sub(r'[^A-Za-z0-9 ]', ' ', teks)        # hapus karakter non-alfanumerik
    teks = re.sub(r'\s+', ' ', teks).strip()           # rapikan spasi
    return teks


# ─── Tahap 2: Normalisasi Slang ───────────────────────────────────────────────

# Pola regex gabungan untuk normalisasi — dikompilasi SEKALI saat modul dimuat.
# Jauh lebih cepat dari loop 300+ re.sub() per teks.
def _buat_pola_normalisasi():
    # Urutkan dari terpanjang ke terpendek supaya "jalan2" diproses sebelum "jalan"
    kata_sorted = sorted(kamus_slang.keys(), key=len, reverse=True)
    pola = r'\b(' + '|'.join(re.escape(k) for k in kata_sorted) + r')\b'
    return re.compile(pola)

_pola_normalisasi = _buat_pola_normalisasi()


def normalisasi_teks(teks: str) -> str:
    """
    Normalisasi kata slang ke bentuk baku — single-pass regex.
    Semua kata di kamus_slang dicocokkan sekaligus dalam satu operasi,
    jauh lebih cepat dari loop 300+ re.sub() per teks.

    Parameter:
        teks (str): teks yang sudah melalui clean_text()
    Return:
        str: teks yang sudah dinormalisasi
    """
    return _pola_normalisasi.sub(lambda m: kamus_slang[m.group(0)], teks)


# ─── Tahap 3: Stopword Removal ────────────────────────────────────────────────

# Remover di-cache di level modul — dibuat SEKALI, dipakai berkali-kali.
# Kalau dibuat ulang tiap panggil → sangat lambat untuk ribuan data.
_remover_cache = None

def _get_remover():
    global _remover_cache
    if _remover_cache is None:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        _remover_cache = StopWordRemoverFactory().create_stop_word_remover()
    return _remover_cache


def hapus_stopword(teks: str) -> str:
    """
    Hapus stopword menggunakan Sastrawi.
    Remover di-cache supaya tidak dibuat ulang tiap panggil.
    """
    return _get_remover().remove(teks)


# ─── Pipeline Lengkap ─────────────────────────────────────────────────────────

def preprocess_full(teks: str) -> dict:
    """
    Jalankan pipeline preprocessing lengkap dan kembalikan setiap tahap.

    Return:
        dict: {
            'teks_clean'        : hasil cleaning,
            'teks_preprocessed' : hasil cleaning + normalisasi + stopword
        }
    """
    teks_clean        = clean_text(teks)
    teks_norm         = normalisasi_teks(teks_clean)
    teks_preprocessed = hapus_stopword(teks_norm)

    return {
        'teks_clean'        : teks_clean,
        'teks_preprocessed' : teks_preprocessed,
    }


# ─── Untuk Prediksi Real-time (CrawlComment) ─────────────────────────────────

def bersihkan_untuk_model(teks: str) -> str:
    """
    Hapus sisa emoji/simbol sebelum masuk TF-IDF vectorizer.
    Hanya huruf a-z, angka, dan spasi yang dipertahankan.
    """
    bersih = re.sub(r'[^a-zA-Z0-9 ]', ' ', teks)
    bersih = re.sub(r'\s+', ' ', bersih).strip()
    return bersih