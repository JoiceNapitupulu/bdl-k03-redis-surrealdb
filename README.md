# Benchmark Basis Data NoSQL untuk Kebutuhan Sistem AI: Redis 8 vs SurrealDB 4

Repositori resmi **Kelompok 3** untuk Tugas **12S3102 Basis Data Lanjut** — Fakultas Informatika dan Teknik Elektro (FITE), Institut Teknologi Del (2026).

Proyek ini membandingkan dua basis data NoSQL lintas kategori secara sistematis pada delapan dimensi (Dimensi 1–7 berbasis literatur, Dimensi 8 berbasis eksperimen benchmark terkontrol 100.000 dokumen + vektor embedding):

* **Redis `8.12.2`** — *In-Memory Key-Value & Data Structure Store* dengan *Redis Query Engine* dan pencarian vektor HNSW *native*.
* **SurrealDB `v4.1.0`** — *Multi-Model Database* (*Document + Graph + Vector*) berbasis mesin penyimpanan persisten *on-disk* **SurrealKV**.

| Anggota Kelompok 3 | NIM | Peran Utama |
| :--- | :--- | :--- |
| **Joice Napitupulu** | `12S24020` | Redis Lead (`bench_redis.py`), Repo & Reproducibility Lead, Paper JICSA Lead |
| **Ester Hasianna Nainggolan** | `12S24050` | SurrealDB Lead (`bench_surrealdb.py`), Eksekutor Benchmark Final 1 Mesin, Visualisasi (`plot_results.py`) & Laporan Lead |

---

## 1. Struktur Repositori

```text
bdl-k03-redis-surrealdb/
├── docker-compose.yml               # Definisi Redis 8.12.2 & SurrealDB v4.1.0 (2 CPU, 4 GB RAM, profile terpisah)
├── requirements.txt                 # Dependensi Python (redis, surrealdb, requests, numpy, pandas, matplotlib)
├── .gitignore                       # Mengabaikan .venv/ dan berkas dataset biner/JSONL hasil generate lokal
├── README.md                        # Panduan reproduksi eksperimen step-by-step
├── data/
│   └── generate_dataset.py          # Generator deterministik 100k dokumen + embedding 128-dim (SEED=42)
├── benchmarks/
│   ├── result_schema.json           # Kontrak skema JSON standar untuk kedua skrip benchmark
│   ├── bench_redis.py               # Skrip benchmark Redis 8.12.2 (5 operasi + docker stats + RDB storage)
│   ├── bench_surrealdb.py           # Skrip benchmark SurrealDB v4.1.0 (5 operasi + docker stats + SurrealKV storage)
│   └── plot_results.py              # Kalkulator mean ± simpangan baku (ddof=1) & generator grafik PNG 300 DPI
└── results/
    ├── summary.csv                  # Ringkasan olahan mean & std dev (n=3)
    ├── raw/                         # Keluaran JSON mentah hasil 3x run final (redis_run1..3 & surrealdb_run1..3)
    └── charts/                      # 5 grafik PNG 300 DPI siap pakai untuk Laporan & Paper JICSA
```

---

## 2. Prasyarat & Lingkungan Pengujian

### Prasyarat Sistem
* **Docker Engine** & **Docker Compose v2** (akses ke image `redis:8.12.2`, `surrealdb/surrealdb:v4.1.0`, dan `alpine` untuk pengukuran volume SurrealDB).
* **Python 3.10+** (beserta `venv` dan `pip`).
* Ruang disk kosong minimal **~2 GB** (untuk citra Docker, berkas dataset `data/` ~87 MB, dan volume sementara selama pengujian).
* Port **`6379`** (Redis) dan **`8000`** (SurrealDB) dalam keadaan bebas.

### Spesifikasi Mesin Uji Final (Single-Host Parity)
Seluruh 6 eksekusi final (3× Redis + 3× SurrealDB) dijalankan pada **satu mesin fisik yang sama** dengan kedua profil kontainer tidak pernah aktif bersamaan serta batas sumber daya kontainer identik (**`cpus: "2.0"`**, **`memory: 4G`**):

| Komponen | Spesifikasi |
| :--- | :--- |
| **OS Host** | Microsoft Windows 11 Home Single Language (build 10.0.26300, backend WSL2) |
| **CPU Host** | 12th Gen Intel(R) Core(TM) i5-1235U (10 core fisik / 12 thread logis) |
| **RAM Host** | 16.078 MB (~16 GB) |
| **Docker Engine** | 29.10.1 |
| **Python** | 3.14.4 (`.venv`) |
| **Citra Basis Data** | `redis:8.12.2` vs `surrealdb/surrealdb:v4.1.0` (`surrealkv:/data/bench.db`) |

---

## 3. Panduan Reproduksi Step-by-Step

### Langkah 1 — Clone Repositori & Siapkan Virtual Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/JoiceNapitupulu/bdl-k03-redis-surrealdb.git
cd bdl-k03-redis-surrealdb

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS / WSL2 (Bash):**
```bash
git clone https://github.com/JoiceNapitupulu/bdl-k03-redis-surrealdb.git
cd bdl-k03-redis-surrealdb

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### Langkah 2 — Bangkitkan Dataset Sintetis Terklaster (`SEED = 42`)

Berkas biner dataset tidak disimpan di GitHub (diabaikan oleh `.gitignore`). Jalankan skrip berikut untuk membangkitkan **100.000 dokumen + vektor embedding `float32` 128-dim** yang 100% identik secara bit:

```bash
python data/generate_dataset.py
```

Berkas yang otomatis dibuat di `data/`:
* `documents_100k.jsonl` (~35,4 MB) — 100.000 dokumen metadata akademik (`id`, `title`, `category`, `faculty`, `year`, `view_count`, `content`).
* `embeddings_100k.npy` (~51,2 MB) — 100.000 vektor ternormalisasi L2 dari 20 centroid topik + derau Gaussian (`sigma = 0.25`).
* `queries_100.npy` — 100 vektor kueri uji.
* `ground_truth_top10.json` — kunci jawaban *exact cosine similarity* Top-10 untuk perhitungan `Recall@10`.
* `benchmark_samples.json` — 1.000 `read_ids` tetap dan 1.000 `update_ids` tetap.

---

### Langkah 3 — Jalankan Benchmark Redis `8.12.2` (3 Repetisi Bersih)

Pastikan tidak ada kontainer SurrealDB yang aktif, lalu jalankan **1 run per siklus** dengan **reset volume bersih (`down -v`)** di antara setiap repetisi agar ukuran disk dan memori terukur murni:

**Run #1:**
```powershell
docker compose --profile redis down -v
docker compose --profile redis up -d
docker exec redis-bench redis-cli ping
python benchmarks/bench_redis.py --runs 1 --start-id 1
```

**Run #2:**
```powershell
docker compose --profile redis down -v
docker compose --profile redis up -d
docker exec redis-bench redis-cli ping
python benchmarks/bench_redis.py --runs 1 --start-id 2
```

**Run #3 (lalu matikan Redis agar tidak berebut resource dengan SurrealDB):**
```powershell
docker compose --profile redis down -v
docker compose --profile redis up -d
docker exec redis-bench redis-cli ping
python benchmarks/bench_redis.py --runs 1 --start-id 3
docker compose --profile redis down -v
```

> Keluaran tersimpan di `results/raw/redis_run1.json` hingga `redis_run3.json`.

---

### Langkah 4 — Jalankan Benchmark SurrealDB `v4.1.0` (3 Repetisi Bersih)

Setelah `redis-bench` dimatikan, jalankan SurrealDB sebanyak 3 kali dengan reset volume bersih di antara tiap run (tiap run membutuhkan sekitar ~4,5–5 menit terutama pada fase *bulk insert* + pembangunan indeks HNSW dan 3 indeks sekunder):

**Run #1:**
```powershell
docker compose --profile surrealdb down -v
docker compose --profile surrealdb up -d
curl.exe -i http://localhost:8000/health   # Linux/macOS: curl -i http://localhost:8000/health
python benchmarks/bench_surrealdb.py 1
```

**Run #2:**
```powershell
docker compose --profile surrealdb down -v
docker compose --profile surrealdb up -d
curl.exe -i http://localhost:8000/health
python benchmarks/bench_surrealdb.py 2
```

**Run #3 (lalu bersihkan kontainer):**
```powershell
docker compose --profile surrealdb down -v
docker compose --profile surrealdb up -d
curl.exe -i http://localhost:8000/health
python benchmarks/bench_surrealdb.py 3
docker compose --profile surrealdb down -v
```

> Keluaran tersimpan di `results/raw/surrealdb_run1.json` hingga `surrealdb_run3.json`.

---

### Langkah 5 — Olah Statistik (`mean ± SD`) & Generate Grafik 300 DPI

```bash
python benchmarks/plot_results.py
```

Skrip ini membaca seluruh berkas `results/raw/*_run*.json`, menghitung `mean` dan simpangan baku sampel (`ddof=1`), mencetak tabel perbandingan ke terminal, memperbarui `results/summary.csv`, serta menyimpan 5 grafik PNG **300 DPI** di `results/charts/`:
1. `throughput.png` — Perbandingan throughput seluruh 5 operasi (`ops/s`, skala logaritmik).
2. `latency_mean.png` — Latensi rata-rata (`ms`) per operasi.
3. `latency_p95_p99.png` — Latensi ekor `p95` dan `p99` (`ms`).
4. `recall_bulk.png` — Perbandingan `Recall@10` dan total waktu `bulk_insert_100k`.
5. `resources.png` — Penggunaan RAM kontainer (`docker stats`, MiB) dan ukuran disk (`/data`, MB).

---

## 4. Desain Benchmark, Kesetaraan Parameter & Catatan Metodologi

Kedua skrip menguji 5 operasi identik dan mengeluarkan format JSON yang mematuhi [`benchmarks/result_schema.json`](benchmarks/result_schema.json):

| Operasi | Beban Uji | Kesetaraan Konfigurasi |
| :--- | :--- | :--- |
| `bulk_insert_100k` | Pembuatan skema/indeks + insert 100.000 dokumen + tunggu indeks siap | Indeks HNSW identik (`COSINE`, `FLOAT32/F32`, `M=16`, `EFC=200`) + indeks filter (`faculty`, `year`, `category`) ikut dihitung dalam durasi bulk |
| `read_by_key_1k` | Baca 1.000 dokumen dari `read_ids` | Warm-up 50 operasi di kedua DB (`HGETALL` vs `SELECT * FROM document:<id>`) |
| `filter_aggregation` | 200× query filter `faculty='FITE'` & `year` 2024–2026 + `GROUP BY category` (`COUNT`, `AVG`) | Warm-up 10 operasi; keduanya memakai indeks sekunder (SurrealDB terverifikasi `BitmapAnd` via `EXPLAIN`) |
| `update_1k` | Update field `view_count` pada 1.000 `update_ids` | `HSET` vs `UPDATE document:<id> SET view_count += 1` |
| `vector_search_top10` | 100 kueri KNN Top-10 terhadap `queries_100.npy` + hitung `Recall@10` | Warm-up 5 kueri; `EF_RUNTIME = 100` (Redis) setara `<|10, 100|>` (SurrealDB) |
| `resources` | Konsumsi RAM & ukuran disk `/data` | Keduanya mengukur RAM kontainer dengan `docker stats --no-stream` |

**Catatan Metodologi Penting:**
* **Protokol Koneksi & Ukuran Batch:** `bench_redis.py` berkomunikasi lewat TCP biner persisten (`redis-py`) dengan *pipelining* `1.000` dokumen/batch, sedangkan `bench_surrealdb.py` menggunakan HTTP REST `/sql` (`requests.post` per permintaan tanpa sesi WebSocket persisten) dengan `batch_size = 100` karena payload 1.000 dokumen JSON bervektor 128-dim (~1,3–1,6 MB) melebihi batas payload HTTP default 1 MiB (`HTTP 413`). Perbedaan overhead koneksi HTTP per permintaan ini memengaruhi latensi titik SurrealDB (`read`, `update`, `vector_search`).
* **Dataset Sintetis Terklaster:** Dataset dibangkitkan secara terprogram untuk mengisolasi performa *storage & retrieval engine* pada batas 4 GB RAM secara adil dan deterministik, bukan data produksi riil.

---

## 5. Ringkasan Hasil Final (`mean ± std`, $n = 3$)

| Metrik | Redis `8.12.2` | SurrealDB `v4.1.0` |
| :--- | :---: | :---: |
| **Bulk Insert 100k — Total Waktu (s)** | `103,461 ± 4,462` | `276,875 ± 4,740` |
| **Bulk Insert 100k — Throughput (ops/s)** | `967,78 ± 42,79` | `361,24 ± 6,14` |
| **Read by Key 1k — Mean (ms)** | `0,789 ± 0,068` | `56,739 ± 3,093` |
| **Filter & Agregasi — Mean (ms)** | `30,057 ± 2,352` | `159,766 ± 2,909` |
| **Update 1k — Mean (ms)** | `0,656 ± 0,122` | `67,298 ± 12,710` |
| **Vector Search Top-10 — Mean (ms)** | `1,833 ± 0,253` | `56,231 ± 1,303` |
| **Vector Search — Recall@10** | `0,665 ± 0,004` | **`0,714 ± 0,010`** |
| **Memori Kontainer — `docker stats` (MiB)** | `303,33 ± 4,53` | `324,77 ± 16,71` |
| **Ukuran Penyimpanan Disk (MB)** | `81,21 ± 0,00` | `282,67 ± 10,97` |

*(Angka lengkap seluruh persentil `p95`/`p99` dan throughput tersedia di [`results/summary.csv`](results/summary.csv).)*

---

## 6. Troubleshooting Singkat

* **PowerShell memblokir aktivasi `.venv`:** Jalankan `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu aktifkan ulang `.\.venv\Scripts\Activate.ps1`.
* **Port `6379` atau `8000` sudah terpakai:** Hentikan layanan Redis/SurrealDB lokal atau kontainer lain sebelum menjalankan `docker compose up -d`.
* **Pengukuran storage SurrealDB gagal (`0.0 MB`):** Pastikan Docker dapat menjalankan image `alpine` dan nama direktori proyek saat menjalankan `docker compose` menghasilkan volume `bdl-k03-redis-surrealdb_surreal_data` (sesuai variabel `VOLUME` di `benchmarks/bench_surrealdb.py`).
* **Membersihkan RAM WSL2 di Windows setelah pengujian:** Setelah `docker compose --profile <db> down -v` dan keluar dari Docker Desktop, jalankan `wsl --shutdown` bila ingin membebaskan seluruh alokasi memori WSL2.
