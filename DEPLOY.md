# Deploy ke Vercel

## 1. Upload proyek

Push folder ini ke GitHub, buka <https://vercel.com/new>, pilih repo-nya, lalu klik **Deploy**.
Framework (Flask), region (Singapura), dan versi Python sudah diatur di `vercel.json` dan `.python-version`.

Setelah selesai, situs menampilkan "Konfigurasi belum lengkap". Itu normal, lanjut ke langkah 2.

## 2. Buat database

MySQL di laptop tidak bisa diakses Vercel, jadi perlu database cloud.

- **Neon Postgres (paling mudah):** di proyek Vercel buka **Storage**, tambahkan **Neon**, pilih region Singapore, lalu hubungkan ke proyek. `DATABASE_URL` terisi otomatis.
- **MySQL cloud (TiDB Cloud, Aiven, dll.):** isi sendiri `DATABASE_URL=mysql://user:password@host:port/nama_db` di langkah 3.

Tabel dibuat otomatis.

## 3. Isi Environment Variables

Di **Settings > Environment Variables**:

| Nama | Isi |
| --- | --- |
| `SECRET_KEY` | Teks acak. Buat dengan `python -c "import secrets; print(secrets.token_hex(32))"` |
| `ADMIN_USERNAME` | Username admin pertama |
| `ADMIN_PASSWORD` | Password admin pertama |

Lalu buka **Deployments** dan klik **Redeploy**. Login admin ada di `/admin/login`.

Jangan ganti `SECRET_KEY` setelah dipakai. Bila diganti, token Apify harus dimasukkan ulang.

## 4. Pindahkan data lama (opsional)

Bila data di MySQL laptop masih diperlukan:

1. Salin `.env.example` menjadi `.env`, lalu isi `DATABASE_URL` dengan nilai dari Vercel.
2. Nyalakan MySQL (XAMPP). Bila password root tidak kosong, tambahkan `MYSQL_PASSWORD=...` di `.env`.
3. Jalankan:

```
pip install -r requirements.txt python-dotenv
python pindah_data.py
```

Data di laptop tidak diubah. Token Apify tidak ikut pindah; masukkan ulang di **Apify Settings**.

## 5. Pelabelan IndoBERT

Torch dan IndoBERT terlalu besar untuk Vercel. Tahap lain (upload, preprocessing, training, evaluasi, crawl TikTok) tetap berjalan di Vercel.

**Dari laptop (gratis).** Isi `.env` dengan `DATABASE_URL` dan `SECRET_KEY` yang sama dengan Vercel, lalu:

```
pip install -r requirements-lokal.txt
python run.py
```

Buka <http://localhost:5000/admin/pelabelan> dan mulai pelabelan. Hasilnya langsung terlihat di situs Vercel karena databasenya sama.

**Langsung di Vercel (berbayar).** Isi `HF_TOKEN` dengan token Hugging Face yang punya izin "Make calls to Inference Providers". Coba dulu dengan dataset kecil.

## Batasan di Vercel

- File CSV maksimal 4 MB.
- Jangan tutup tab saat preprocessing atau pelabelan berjalan. Bila tertutup, progres tidak hilang; buka lagi halamannya untuk melanjutkan.

## Mengubah tampilan

Bila menambah class Tailwind di template, bangun ulang CSS sebelum push:

```
cd frontend
npm install
npm run build
```
