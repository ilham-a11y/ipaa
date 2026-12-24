# app/routes/main.py
from flask import Blueprint, render_template, request, jsonify, redirect, url_for, flash
from flask_login import login_required, current_user
from app.models import Dataset, DataItem, ModelMetric, CrawlVideo, CrawlComment
from app.utils import generate_insight, get_word_frequencies
from app.ml.predictor import predict_text
from app.ml.normalisasi import clean_text, normalisasi_teks, hapus_stopword, bersihkan_untuk_model
from app import db
import app.tiktok_apify as tiktok_apify
from app.tiktok_apify import ApifyNotConfigured, ApifySaldoHabis
from datetime import datetime
import re

main_bp = Blueprint('main', __name__)

# Regex validasi URL TikTok
_TIKTOK_URL_RE = re.compile(
    r'^https?://(www\.|vt\.|vm\.)?tiktok\.com/', re.IGNORECASE
)

# ─── Default stats ────────────────────────────────────────────────────────────

_DEFAULT_STATS = {
    'total'   : 0,
    'positive': 0,
    'negative': 0,
    'neutral' : 0,
    'pos_pct' : 0.0,
    'neg_pct' : 0.0,
    'neu_pct' : 0.0,
    'positif' : 0,
    'negatif' : 0,
    'netral'  : 0,
    'pct_pos' : 0.0,
    'pct_neg' : 0.0,
    'pct_neu' : 0.0,
}


def _get_aktif():
    """Ambil dataset aktif beserta statistik sentimen dari DataItem berlabel."""
    dataset = Dataset.query.filter_by(is_aktif=True).first()

    if not dataset:
        return None, dict(_DEFAULT_STATS), None

    # Ambil hanya item yang sudah dilabeli
    items = (DataItem.query
             .filter_by(dataset_id=dataset.id)
             .filter(DataItem.sentimen.isnot(None))
             .all())
    total = len(items)

    if total == 0:
        return dataset, dict(_DEFAULT_STATS), None

    sl  = [i.sentimen for i in items]
    pos = sl.count('positive')
    neg = sl.count('negative')
    neu = sl.count('neutral')

    pos_pct = round(pos / total * 100, 1)
    neg_pct = round(neg / total * 100, 1)
    neu_pct = round(neu / total * 100, 1)

    stats = {
        'total'   : total,
        'positive': pos,
        'negative': neg,
        'neutral' : neu,
        'pos_pct' : pos_pct,
        'neg_pct' : neg_pct,
        'neu_pct' : neu_pct,
        'positif' : pos,
        'negatif' : neg,
        'netral'  : neu,
        'pct_pos' : pos_pct,
        'pct_neg' : neg_pct,
        'pct_neu' : neu_pct,
    }

    metrik = ModelMetric.query.filter_by(dataset_id=dataset.id).first()
    return dataset, stats, metrik


# ─── Homepage ─────────────────────────────────────────────────────────────────

@main_bp.route('/')
def index():
    dataset, stats, metrik = _get_aktif()

    insights   = []
    word_freq  = []
    sample_pos = []
    sample_neg = []
    sample_neu = []

    jumlah_akun = 0

    if dataset:
        from sqlalchemy import func
        jumlah_akun = (db.session.query(func.count(func.distinct(DataItem.username)))
                       .filter(DataItem.dataset_id == dataset.id)
                       .filter(DataItem.username.isnot(None))
                       .filter(DataItem.username != '-')
                       .filter(DataItem.username != '')
                       .scalar()) or 0

    if dataset and stats['total'] > 0:
        items = (DataItem.query
                 .filter_by(dataset_id=dataset.id)
                 .filter(DataItem.sentimen.isnot(None))
                 .all())
        texts = [i.teks_asli for i in items]

        import pandas as pd
        df_items = pd.DataFrame({'sentimen': [i.sentimen for i in items]})
        insights  = generate_insight(df_items)

        word_freq = get_word_frequencies(texts, top_n=25)

        sample_pos = (DataItem.query
                      .filter_by(dataset_id=dataset.id, sentimen='positive')
                      .limit(3).all())
        sample_neg = (DataItem.query
                      .filter_by(dataset_id=dataset.id, sentimen='negative')
                      .limit(3).all())
        sample_neu = (DataItem.query
                      .filter_by(dataset_id=dataset.id, sentimen='neutral')
                      .limit(3).all())

    return render_template(
        'user/index.html',
        dataset     = dataset,
        stats       = stats,
        metrik      = metrik,
        insights    = insights,
        word_freq   = word_freq,
        sample_pos  = sample_pos,
        sample_neg  = sample_neg,
        sample_neu  = sample_neu,
        jumlah_akun = jumlah_akun,
    )


@main_bp.route('/analisis')
def analisis():
    dataset, stats, metrik = _get_aktif()
    return render_template(
        'user/analisis.html',
        dataset=dataset,
        stats=stats,
        metrik=metrik,
    )


# ─── API Crawl TikTok ─────────────────────────────────────────────────────────

def _validasi_url_tiktok(url: str):
    url = (url or '').strip()
    if not url:
        return False, 'URL tidak boleh kosong.'
    if not _TIKTOK_URL_RE.match(url):
        return False, 'URL harus berupa link video TikTok yang valid.'
    return True, url


@main_bp.route('/api/crawl-tiktok/start', methods=['POST'])
def api_crawl_tiktok_start():
    data  = request.get_json() or {}
    valid, hasil = _validasi_url_tiktok(data.get('url', ''))
    if not valid:
        return jsonify({'error': hasil}), 400

    url = hasil

    # Cek cache
    existing = CrawlVideo.query.filter_by(submitted_url=url).first()
    if existing:
        return jsonify({
            'cached'  : True,
            'video_id': existing.id,
            'status'  : existing.status,
        })

    try:
        hasil_run = tiktok_apify.start_crawl(url)
    except ApifyNotConfigured as e:
        return jsonify({'error': str(e)}), 503
    except ApifySaldoHabis as e:
        return jsonify({'error': str(e)}), 503
    except Exception as e:
        return jsonify({'error': f'Gagal memulai crawling: {str(e)}'}), 502

    video = CrawlVideo(
        submitted_url    = url,
        status           = 'crawling',
        apify_run_id     = hasil_run['run_id'],
        apify_dataset_id = hasil_run['dataset_id'],
    )
    db.session.add(video)
    db.session.commit()

    return jsonify({
        'cached'  : False,
        'video_id': video.id,
        'run_id'  : hasil_run['run_id'],
        'status'  : 'crawling',
    })


@main_bp.route('/api/crawl-tiktok/status/<int:video_id>')
def api_crawl_tiktok_status(video_id):
    video = CrawlVideo.query.get_or_404(video_id)

    if video.status != 'crawling':
        return jsonify({'status': video.status, 'video_id': video.id})

    try:
        info = tiktok_apify.cek_status_run(video.apify_run_id)
    except Exception as e:
        return jsonify({'error': str(e)}), 502

    apify_status = info.get('status')

    if apify_status == 'SUCCEEDED':
        try:
            komentar_raw = tiktok_apify.ambil_komentar(video.apify_dataset_id)
            bulk = []
            for item in komentar_raw:
                if not item.get('text', '').strip():
                    continue
                bulk.append(CrawlComment(
                    video_id        = video.id,
                    cid             = item['cid'],
                    full_text       = item['text'],
                    unique_id       = item.get('uniqueId'),
                    digg_count      = item.get('diggCount', 0),
                    create_time_iso = item.get('createTimeISO'),
                ))
            db.session.bulk_save_objects(bulk)
            video.status          = 'siap_dianalisis'
            video.jumlah_komentar = len(bulk)
            db.session.commit()
        except Exception as e:
            video.status        = 'gagal'
            video.error_message = str(e)[:255]
            db.session.commit()

    elif apify_status in ('FAILED', 'ABORTED', 'TIMED-OUT'):
        video.status        = 'gagal'
        video.error_message = f'Apify run {apify_status}'
        db.session.commit()

    return jsonify({'status': video.status, 'video_id': video.id})


@main_bp.route('/api/crawl-tiktok/komentar/<int:video_id>')
def api_crawl_tiktok_komentar(video_id):
    video    = CrawlVideo.query.get_or_404(video_id)
    komentar = CrawlComment.query.filter_by(video_id=video.id).all()

    return jsonify({
        'video_id'       : video.id,
        'dianalisis'     : video.dianalisis,
        'jumlah_komentar': video.jumlah_komentar,
        'komentar'       : [
            {
                'cid'             : c.cid,
                'teks'            : c.full_text,
                'teks_normalisasi': c.teks_normalisasi,
                'unique_id'       : c.unique_id,
                'digg_count'      : c.digg_count,
                'sentimen'        : c.sentimen,
                'confidence'      : c.confidence,
                'dilewati'        : bool(video.dianalisis and c.sentimen is None),
            }
            for c in komentar
        ],
    })


@main_bp.route('/api/analisis-crawl/<int:video_id>', methods=['POST'])
def api_analisis_crawl(video_id):
    video = CrawlVideo.query.get_or_404(video_id)

    if video.status not in ('siap_dianalisis', 'selesai'):
        return jsonify({'error': 'Video ini belum siap dianalisis.'}), 400

    komentar_list = CrawlComment.query.filter_by(video_id=video.id).all()
    if not komentar_list:
        return jsonify({'error': 'Tidak ada komentar untuk dianalisis.'}), 400

    counts          = {'positive': 0, 'negative': 0, 'neutral': 0}
    results         = []
    jumlah_dilewati = 0

    for comment in komentar_list:
        # Cek apakah ada teks bermakna setelah preprocessing
        cek = bersihkan_untuk_model(
            hapus_stopword(
                normalisasi_teks(
                    clean_text(str(comment.full_text))
                )
            )
        )

        if not cek:
            comment.sentimen         = None
            comment.confidence       = None
            comment.teks_normalisasi = None
            jumlah_dilewati += 1
            results.append({
                'cid'             : comment.cid,
                'teks'            : comment.full_text,
                'teks_normalisasi': None,
                'unique_id'       : comment.unique_id,
                'digg_count'      : comment.digg_count,
                'sentimen'        : None,
                'confidence'      : None,
                'dilewati'        : True,
            })
            continue

        pred = predict_text(comment.full_text)
        if pred is None:
            return jsonify({'error': 'Model SVM belum tersedia. Hubungi admin.'}), 503

        comment.sentimen         = pred['sentimen']
        comment.confidence       = pred['confidence']
        comment.teks_normalisasi = pred['teks_normalisasi']

        counts[pred['sentimen']] = counts.get(pred['sentimen'], 0) + 1
        results.append({
            'cid'             : comment.cid,
            'teks'            : comment.full_text,
            'teks_normalisasi': pred['teks_normalisasi'],
            'unique_id'       : comment.unique_id,
            'digg_count'      : comment.digg_count,
            'sentimen'        : pred['sentimen'],
            'confidence'      : pred['confidence'],
            'dilewati'        : False,
        })

    total = len(komentar_list) - jumlah_dilewati
    video.jumlah_positif   = counts['positive']
    video.jumlah_negatif   = counts['negative']
    video.jumlah_netral    = counts['neutral']
    video.dianalisis       = True
    video.status           = 'selesai'
    video.waktu_dianalisis = datetime.utcnow()
    db.session.commit()

    jumlah_akun = len(set(
        r['unique_id'] for r in results
        if r.get('unique_id') and r['unique_id'] not in ('-', '')
    ))

    return jsonify({
        'video_id'        : video.id,
        'total'           : total,
        'jumlah_dilewati' : jumlah_dilewati,
        'jumlah_akun'     : jumlah_akun,
        'counts'          : counts,
        'pct'             : {
            'positive': round(counts['positive'] / total * 100, 1) if total else 0.0,
            'negative': round(counts['negative'] / total * 100, 1) if total else 0.0,
            'neutral' : round(counts['neutral']  / total * 100, 1) if total else 0.0,
        },
        'results': results,
    })


# ─── Riwayat ──────────────────────────────────────────────────────────────────

@main_bp.route('/riwayat')
def riwayat():
    page   = request.args.get('page', 1, type=int)
    videos = (CrawlVideo.query
              .order_by(CrawlVideo.waktu_crawl.desc())
              .paginate(page=page, per_page=15, error_out=False))
    return render_template('user/riwayat.html', videos=videos)


@main_bp.route('/riwayat/<int:video_id>')
def riwayat_detail(video_id):
    video    = CrawlVideo.query.get_or_404(video_id)
    komentar = (CrawlComment.query
                .filter_by(video_id=video.id)
                .order_by(CrawlComment.id)
                .all())
    return render_template(
        'user/riwayat_detail.html',
        video=video,
        komentar=komentar,
    )


@main_bp.route('/riwayat/<int:video_id>/hapus', methods=['POST'])
@login_required
def riwayat_hapus(video_id):
    video = CrawlVideo.query.get_or_404(video_id)
    db.session.delete(video)
    db.session.commit()

    if request.is_json or request.headers.get('Accept') == 'application/json':
        return jsonify({'success': True, 'video_id': video_id})

    flash('Riwayat berhasil dihapus.', 'success')
    return redirect(url_for('main.riwayat'))


# ─── Laporan ──────────────────────────────────────────────────────────────────

@main_bp.route('/laporan')
def laporan():
    videos_selesai = CrawlVideo.query.filter_by(status='selesai').all()

    if not videos_selesai:
        return render_template(
            'user/laporan.html',
            ada_data    = False,
            jumlah_video= 0,
        )

    video_ids      = [v.id for v in videos_selesai]
    semua_komentar = (CrawlComment.query
                      .filter(CrawlComment.video_id.in_(video_ids))
                      .filter(CrawlComment.sentimen.isnot(None))
                      .all())

    total = len(semua_komentar)
    pos   = sum(1 for c in semua_komentar if c.sentimen == 'positive')
    neg   = sum(1 for c in semua_komentar if c.sentimen == 'negative')
    neu   = sum(1 for c in semua_komentar if c.sentimen == 'neutral')

    stats = {
        'total'       : total,
        'positive'    : pos,
        'negative'    : neg,
        'neutral'     : neu,
        'pct_positive': round(pos / total * 100, 1) if total else 0.0,
        'pct_negative': round(neg / total * 100, 1) if total else 0.0,
        'pct_neutral' : round(neu / total * 100, 1) if total else 0.0,
    }

    teks_positif      = [c.full_text for c in semua_komentar if c.sentimen == 'positive']
    teks_negatif      = [c.full_text for c in semua_komentar if c.sentimen == 'negative']
    teks_netral       = [c.full_text for c in semua_komentar if c.sentimen == 'neutral']

    word_freq_positif = get_word_frequencies(teks_positif, top_n=10)
    word_freq_negatif = get_word_frequencies(teks_negatif, top_n=10)
    word_freq_netral  = get_word_frequencies(teks_netral,  top_n=10)

    return render_template(
        'user/laporan.html',
        ada_data         = True,
        jumlah_video     = len(videos_selesai),
        stats            = stats,
        word_freq_positif= word_freq_positif,
        word_freq_negatif= word_freq_negatif,
        word_freq_netral = word_freq_netral,
        videos_selesai   = videos_selesai,
    )