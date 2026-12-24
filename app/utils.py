# app/utils.py
def hitung_sentimen(dataset_id: int) -> dict:
    """
    Jumlah item per sentimen, dihitung oleh database supaya ribuan teks
    tidak perlu ikut terkirim hanya untuk dihitung.

    Return: {'positive': int, 'negative': int, 'neutral': int}
    """
    from app import db
    from app.models import DataItem

    baris = (db.session.query(DataItem.sentimen, db.func.count(DataItem.id))
             .filter(DataItem.dataset_id == dataset_id)
             .filter(DataItem.sentimen.isnot(None))
             .group_by(DataItem.sentimen)
             .all())
    return {'positive': 0, 'negative': 0, 'neutral': 0, **dict(map(tuple, baris))}


def generate_insight(counts: dict) -> list:
    """
    Generate insight otomatis dari jumlah komentar per sentimen.

    Parameter:
        counts: {'positive': int, 'negative': int, 'neutral': int}
    Return:
        list of dict: [{'title': str, 'body': str}, ...]
    """
    pos = counts.get('positive', 0)
    neg = counts.get('negative', 0)
    neu = counts.get('neutral',  0)

    total    = pos + neg + neu
    insights = []

    if total == 0:
        return insights

    label_map = {
        'positive': 'positif',
        'negative': 'negatif',
        'neutral' : 'netral',
    }

    # Insight 1: sentimen dominan
    per_label    = {'positive': pos, 'negative': neg, 'neutral': neu}
    dominant     = max(per_label, key=per_label.get)
    dominant_pct = round(per_label[dominant] / total * 100, 1)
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
