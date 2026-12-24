"""
Wrapper untuk semua interaksi dengan Apify API.

Desain kunci (lihat diskusi desain):
- TIDAK pakai client.actor(...).call() yang blocking — itu menahan request
  Flask sampai run selesai, yang bisa berarti menit untuk video dengan
  banyak komentar. Apify sendiri membatasi sync call ke maks 300 detik.
- Sebagai gantinya pakai pola start() + polling status dari frontend.
  start_crawl() langsung mengembalikan run_id begitu run dimulai, tanpa
  menunggu selesai.
"""
import os
from datetime import datetime

from apify_client import ApifyClient
from apify_client.errors import ApifyApiError

from app import db
from app.models import ApifySetting

# ID actor "TikTok Comments Scraper" yang dipakai (lihat notebook Colab asli).
TIKTOK_COMMENTS_ACTOR_ID = "BDec00yAmCm1QbMEI"

# Hanya komentar top-level (tanpa balasan) — lihat rekomendasi desain:
# bag-of-words/TF-IDF kesulitan menilai sentimen balasan yang butuh konteks
# percakapan, dan balasan menambah volume tanpa menambah insight sepadan.
DEFAULT_RUN_INPUT_EXTRA = {
    "excludePinnedPosts": False,
    "maxRepliesPerComment": 0,
}


class ApifyNotConfigured(Exception):
    """Belum ada token Apify yang diset admin."""
    pass


class ApifySaldoHabis(Exception):
    """Saldo/limit Apify sudah terpakai penuh."""
    pass


def _get_client():
    """Bangun ApifyClient dari token yang tersimpan di database (terenkripsi)."""
    setting = ApifySetting.get_aktif()
    if not setting:
        raise ApifyNotConfigured(
            "Token Apify belum diset. Silakan hubungi admin untuk konfigurasi."
        )
    token = setting.get_token()
    return ApifyClient(token), setting


def cek_saldo(simpan_ke_db=True):
    """
    Cek pemakaian bulanan & limit akun Apify yang aktif.
    Mengembalikan dict {usage_usd, limit_usd, pct, status} atau None jika
    belum ada token yang diset.

    Dipanggil saat: admin buka halaman Apify Settings, dan sebelum user
    mencoba crawl (untuk keputusan tampilkan alert atau tidak).
    """
    client, setting = _get_client()

    try:
        user_client = client.user()
        usage = user_client.monthly_usage()
        limits = user_client.limits()
    except ApifyApiError as e:
        if simpan_ke_db:
            setting.last_check_error = str(e)
            setting.last_checked = datetime.utcnow()
            db.session.commit()
        raise

    # Struktur response: usage berisi 'monthlyServiceUsage' / total biaya
    # bulan ini; limits berisi 'maxMonthlyUsageUsd' (batas plan aktif).
    usage_usd = _extract_usage_usd(usage)
    limit_usd = _extract_limit_usd(limits)

    if simpan_ke_db:
        setting.last_usage_usd = usage_usd
        setting.last_limit_usd = limit_usd
        setting.last_checked = datetime.utcnow()
        setting.last_check_error = None
        db.session.commit()

    return {
        'usage_usd': usage_usd,
        'limit_usd': limit_usd,
        'pct': round((usage_usd / limit_usd) * 100, 1) if limit_usd else None,
    }


def _extract_usage_usd(usage_response):
    """
    Ekstrak total biaya bulan ini dari response monthly_usage().
    Bentuk persis field bisa berbeda antar versi API, jadi kita coba
    beberapa kemungkinan key secara defensif.
    """
    if usage_response is None:
        return 0.0
    # apify-client mengembalikan dict (atau objek mirip dict)
    data = usage_response if isinstance(usage_response, dict) else dict(usage_response)
    for key in ('monthlyServiceUsage', 'totalUsageCreditsUsd', 'usage'):
        if key in data and isinstance(data[key], (int, float)):
            return float(data[key])
    # fallback: jika ada sub-dict 'total'
    total = data.get('total')
    if isinstance(total, (int, float)):
        return float(total)
    return 0.0


def _extract_limit_usd(limits_response):
    if limits_response is None:
        return None
    data = limits_response if isinstance(limits_response, dict) else dict(limits_response)
    for key in ('maxMonthlyUsageUsd', 'monthlyUsageCreditsUsd', 'limit'):
        if key in data and isinstance(data[key], (int, float)):
            return float(data[key])
    current = data.get('current') or {}
    if isinstance(current, dict) and isinstance(current.get('maxMonthlyUsageUsd'), (int, float)):
        return float(current['maxMonthlyUsageUsd'])
    return None


def pastikan_saldo_cukup():
    """
    Dipanggil sebelum memulai crawl baru. Memakai cache di database
    (tidak selalu panggil Apify live, supaya cepat) — kecuali cache
    sudah kritis, baru kita refresh live untuk pastikan.

    Raises ApifySaldoHabis jika status sudah 'kritis'.
    """
    setting = ApifySetting.get_aktif()
    if not setting:
        raise ApifyNotConfigured("Layanan crawling belum dikonfigurasi.")

    if setting.status_saldo == 'kritis':
        # Re-check sekali lagi secara live, untuk kemungkinan admin baru
        # saja top up / ganti token tapi cache belum sempat refresh.
        try:
            cek_saldo()
            setting = ApifySetting.get_aktif()
        except Exception:
            pass

    if setting.status_saldo == 'kritis':
        raise ApifySaldoHabis(
            "Maaf, layanan crawling sedang tidak tersedia. Silakan coba lagi nanti."
        )


def start_crawl(video_url: str, max_comments: int = 1000):
    """
    Mulai crawl komentar TikTok secara ASYNC (tidak blocking).
    Mengembalikan dict {run_id, dataset_id}.

    max_comments default 1000 — bukan blocking concern lagi (karena kita
    pakai start+poll), jadi nilai besar aman dipakai sesuai keputusan
    untuk menerima durasi tunggu lebih lama demi cakupan data lebih besar.
    """
    pastikan_saldo_cukup()
    client, _ = _get_client()

    run_input = {
        "commentsPerPost": max_comments,
        "postURLs": [video_url],
        "resultsPerPage": 1000,
        **DEFAULT_RUN_INPUT_EXTRA,
    }

    try:
        run = client.actor(TIKTOK_COMMENTS_ACTOR_ID).start(run_input=run_input)
    except ApifyApiError as e:
        # Tangkap error terkait saldo/limit secara eksplisit, supaya
        # pesan ke user tetap netral (lihat pastikan_saldo_cukup di atas
        # untuk alur normal; ini menangkap kasus race condition).
        msg = str(e).lower()
        if 'limit' in msg or 'usage' in msg or 'payment' in msg:
            raise ApifySaldoHabis(
                "Maaf, layanan crawling sedang tidak tersedia. Silakan coba lagi nanti."
            ) from e
        raise

    return {
        'run_id': run['id'],
        'dataset_id': run.get('defaultDatasetId'),
    }


def cek_status_run(run_id: str):
    """
    Cek status run yang sedang berjalan. Dipanggil berulang (polling)
    dari endpoint /api/crawl-tiktok/status/<run_id>.

    Mengembalikan dict {status, dataset_id} di mana status salah satu:
    'READY', 'RUNNING', 'SUCCEEDED', 'FAILED', 'ABORTED', 'TIMED-OUT'.
    """
    client, _ = _get_client()
    run_client = client.run(run_id)
    run_info = run_client.get()

    if run_info is None:
        return {'status': 'NOT_FOUND', 'dataset_id': None}

    return {
        'status': run_info.get('status'),
        'dataset_id': run_info.get('defaultDatasetId'),
    }


def ambil_komentar(dataset_id: str):
    """
    Ambil semua item dari dataset hasil crawl yang sudah SUCCEEDED.
    Hanya mengembalikan field yang relevan untuk sistem (lihat desain):
    cid, text, createTimeISO, uniqueId, diggCount.

    Komentar balasan (repliesToId tidak null) di-filter keluar sebagai
    pengaman tambahan, meskipun run_input sudah set maxRepliesPerComment=0.
    """
    client, _ = _get_client()
    items = []
    for item in client.dataset(dataset_id).iterate_items():
        # Pengaman: lewati item yang ternyata balasan (replies_to_id terisi)
        if item.get('repliesToId'):
            continue
        items.append({
            'cid': str(item.get('cid', '')),
            'text': item.get('text', ''),
            'createTimeISO': item.get('createTimeISO'),
            'uniqueId': item.get('uniqueId'),
            'diggCount': item.get('diggCount', 0),
        })
    return items