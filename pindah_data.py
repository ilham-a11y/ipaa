"""
Salin data dari MySQL di laptop ke database cloud. Jalankan sekali saja:

    python pindah_data.py

Sumber : MYSQL_HOST, MYSQL_USER, dst. (default: MySQL lokal, sentimen_jalan_bone)
Tujuan : DATABASE_URL

Data sumber hanya dibaca, tidak diubah. Token Apify tidak ikut disalin karena
terenkripsi dengan SECRET_KEY lama; masukkan ulang di menu Apify Settings.
"""
import os
import sys

from sqlalchemy import create_engine, func, insert, inspect, select, text
from sqlalchemy.exc import OperationalError

import config
from app import db
from app import models  # noqa: F401  (mendaftarkan semua tabel)

DILEWATI = {'apify_setting'}
POTONGAN = 500


def main():
    if not os.environ.get('DATABASE_URL'):
        sys.exit('DATABASE_URL (database tujuan) belum diisi.')

    url_asal, url_tujuan = config.mysql_dari_env(), config.siapkan_url()
    asal   = create_engine(url_asal,   **config.opsi_engine(url_asal))
    tujuan = create_engine(url_tujuan, **config.opsi_engine(url_tujuan))

    print(f'Dari : {url_asal.host}/{url_asal.database}')
    print(f'Ke   : {url_tujuan.host}/{url_tujuan.database}\n')

    db.metadata.create_all(tujuan)
    tabel_asal = set(inspect(asal).get_table_names())

    # Satu transaksi: bila gagal di tengah jalan, tujuan tetap kosong
    with asal.connect() as baca, tujuan.begin() as tulis:
        for nama in ('dataset', 'crawl_video'):
            if tulis.scalar(select(func.count()).select_from(db.metadata.tables[nama])):
                sys.exit(f"Dibatalkan: tabel '{nama}' di database tujuan sudah berisi data.")

        for tabel in db.metadata.sorted_tables:
            if tabel.name in DILEWATI or tabel.name not in tabel_asal:
                continue
            if tabel.name == 'admin':
                jumlah = _salin_admin(baca, tulis, tabel)
            else:
                jumlah = _salin(baca, tulis, tabel)
            print(f'  {tabel.name:16} {jumlah:>7,} baris')

    print('\nSelesai.')


def _salin(baca, tulis, tabel) -> int:
    jumlah, id_terakhir = 0, 0
    while True:
        baris = baca.execute(
            select(tabel).where(tabel.c.id > id_terakhir).order_by(tabel.c.id).limit(POTONGAN)
        ).mappings().all()
        if not baris:
            break
        tulis.execute(insert(tabel), [dict(b) for b in baris])
        id_terakhir = baris[-1]['id']
        jumlah     += len(baris)

    # Postgres tidak menaikkan nomor urut sendiri bila id diisi manual
    if jumlah and tulis.dialect.name == 'postgresql':
        tulis.execute(
            text('SELECT setval(pg_get_serial_sequence(:t, :k), :n)'),
            {'t': tabel.name, 'k': 'id', 'n': id_terakhir},
        )
    return jumlah


def _salin_admin(baca, tulis, tabel) -> int:
    """Admin yang username-nya sudah ada di tujuan dibiarkan."""
    ada    = set(tulis.scalars(select(tabel.c.username)))
    jumlah = 0
    for b in baca.execute(select(tabel)).mappings():
        if b['username'] in ada:
            continue
        tulis.execute(insert(tabel), {k: v for k, v in b.items() if k != 'id'})
        jumlah += 1
    return jumlah


if __name__ == '__main__':
    try:
        main()
    except OperationalError as e:
        sys.exit(f'Gagal: {e.orig}')
