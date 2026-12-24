# app/utils.py
import os
import pandas as pd
from flask import current_app


def allowed_file(filename: str) -> bool:
    """Cek apakah ekstensi file diizinkan."""
    return (
        '.' in filename and
        filename.rsplit('.', 1)[1].lower()
        in current_app.config.get('ALLOWED_EXTENSIONS', {'csv'})
    )


def generate_insight(df_items: pd.DataFrame) -> list:
    """
    Generate insight otomatis dari DataFrame berlabel.

    Parameter:
        df_items: DataFrame dengan kolom 'sentimen'
    Return:
        list of dict: [{'title': str, 'body': str}, ...]
    """
    counts   = df_items['sentimen'].value_counts()
    total    = len(df_items)
    insights = []

    if total == 0:
        return insights

    pos = counts.get('positive', 0)
    neg = counts.get('negative', 0)
    neu = counts.get('neutral',  0)

    label_map = {
        'positive': 'positif',
        'negative': 'negatif',
        'neutral' : 'netral',
    }

    # Insight 1: sentimen dominan
    dominant     = counts.idxmax()
    dominant_pct = round(counts.max() / total * 100, 1)
    insights.append({
        'title': f'Sentimen {label_map[dominant]} mendominasi',
        'body' : (
            f'Sebanyak {dominant_pct}% komentar bersentimen '
            f'{label_map[dominant]} dari total {total:,} data yang dianalisis.'
        ),
    })

    # Insight 2: gap positif vs negatif
    if pos > 0 and neg > 0:
        gap = abs(round((pos - neg) / total * 100, 1))
        if pos > neg:
            insights.append({
                'title': 'Dukungan lebih besar dari penolakan',
                'body' : (
                    f'Sentimen positif unggul {gap}% dibanding negatif, '
                    f'mengindikasikan respons publik yang cenderung mendukung.'
                ),
            })
        else:
            insights.append({
                'title': 'Penolakan lebih besar dari dukungan',
                'body' : (
                    f'Sentimen negatif unggul {gap}% dibanding positif, '
                    f'mengindikasikan resistensi publik yang cukup kuat.'
                ),
            })

    # Insight 3: proporsi netral tinggi
    neu_pct = round(neu / total * 100, 1)
    if neu_pct >= 20:
        insights.append({
            'title': 'Cukup banyak respons netral',
            'body' : (
                f'{neu_pct}% komentar bersifat netral, menunjukkan sebagian '
                f'publik belum mengambil sikap yang tegas.'
            ),
        })

    return insights


def get_word_frequencies(texts: list, sentimen: str = None, top_n: int = 20) -> list:
    """
    Hitung frekuensi kata dari koleksi teks.

    Parameter:
        texts   : list of str
        sentimen: filter opsional (tidak dipakai di sini, gunakan filter sebelum memanggil)
        top_n   : jumlah kata teratas yang dikembalikan
    Return:
        list of (kata, frekuensi) sorted descending
    """
    from collections import Counter

    stopwords_extra = {
        'yang', 'dan', 'di', 'ke', 'dari', 'ini', 'itu', 'dengan',
        'untuk', 'pada', 'adalah', 'ada', 'tidak', 'saya', 'kita',
        'kami', 'mereka', 'juga', 'sudah', 'akan', 'bisa', 'lebih',
        'atau', 'tapi', 'jika', 'karena', 'oleh', 'telah', 'bahwa',
        'agar', 'apa', 'lagi', 'maka', 'pun', 'ya', 'yg', 'nya',
        'nya', 'juga', 'sih', 'deh', 'dong', 'lah', 'kan',
    }

    all_words = []
    for text in texts:
        words = str(text).lower().split()
        all_words.extend([
            w for w in words
            if w not in stopwords_extra and len(w) > 2
        ])

    counter = Counter(all_words)
    return counter.most_common(top_n)