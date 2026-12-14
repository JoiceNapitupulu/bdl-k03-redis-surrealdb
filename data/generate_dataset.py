import json
import os
import time
import numpy as np

SEED = 42
NUM_RECORDS = 100_000
VECTOR_DIM = 128
NUM_CLUSTERS = 20
NUM_QUERIES = 100
TOP_K = 10
SAMPLE_OPS = 1_000

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

CATEGORIES = ["kurikulum", "peraturan", "silabus", "beasiswa", "riset", "layanan"]
FACULTIES = ["FITE", "FTI", "FB", "Vokasi"]
TOPICS = [
    "Basis Data Lanjut dan Arsitektur NoSQL",
    "Kecerdasan Buatan dan Retrieval-Augmented Generation",
    "Panduan Penyusunan Tugas Akhir dan Skripsi",
    "Kebijakan Pengisian KRS dan Prasyarat Mata Kuliah",
    "Prosedur Magang Mandiri dan Kerja Praktik Industri",
    "Beasiswa Prestasi Akademik dan Bantuan Pendidikan",
    "Tata Tertib Asrama dan Kehidupan Kampus",
    "Pengembangan Aplikasi Web dan Sistem Terdistribusi",
    "Keamanan Siber dan Infrastruktur Jaringan",
    "Publikasi Jurnal Ilmiah dan Penelitian LPPM",
]


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (mat / norms).astype(np.float32)


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    print(f"[1/4] Membuat {NUM_RECORDS:,} embedding terklaster ({VECTOR_DIM}-dim)...")

    # Buat 20 centroid topik agar struktur ruang vektor realistis untuk indeks HNSW
    centroids = rng.normal(0.0, 1.0, size=(NUM_CLUSTERS, VECTOR_DIM)).astype(np.float32)
    centroids = l2_normalize(centroids)

    cluster_ids = rng.integers(0, NUM_CLUSTERS, size=NUM_RECORDS)
    noise = rng.normal(0.0, 0.25, size=(NUM_RECORDS, VECTOR_DIM)).astype(np.float32)
    embeddings = l2_normalize(centroids[cluster_ids] + noise)

    emb_path = os.path.join(OUT_DIR, "embeddings_100k.npy")
    np.save(emb_path, embeddings)

    print(f"[2/4] Membuat {NUM_RECORDS:,} dokumen metadata & teks...")
    docs_path = os.path.join(OUT_DIR, "documents_100k.jsonl")
    cat_indices = rng.integers(0, len(CATEGORIES), size=NUM_RECORDS)
    fac_indices = rng.integers(0, len(FACULTIES), size=NUM_RECORDS)
    topic_indices = rng.integers(0, len(TOPICS), size=NUM_RECORDS)
    years = rng.integers(2021, 2027, size=NUM_RECORDS)
    view_counts = rng.integers(10, 5000, size=NUM_RECORDS)

    with open(docs_path, "w", encoding="utf-8") as f:
        for i in range(NUM_RECORDS):
            doc_id = f"doc_{i:06d}"
            cat = CATEGORIES[cat_indices[i]]
            fac = FACULTIES[fac_indices[i]]
            topic = TOPICS[topic_indices[i]]
            yr = int(years[i])
            views = int(view_counts[i])
            record = {
                "id": doc_id,
                "title": f"{topic} #{i}",
                "category": cat,
                "faculty": fac,
                "year": yr,
                "view_count": views,
                "content": (
                    f"Dokumen resmi {fac} tahun {yr} kategori {cat} mengenai {topic}. "
                    f"Nomor referensi arsip akademik {doc_id} untuk sistem informasi dan AI."
                ),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[3/4] Membuat {NUM_QUERIES} vektor query & menghitung exact ground truth Top-{TOP_K}...")
    q_clusters = rng.integers(0, NUM_CLUSTERS, size=NUM_QUERIES)
    q_noise = rng.normal(0.0, 0.25, size=(NUM_QUERIES, VECTOR_DIM)).astype(np.float32)
    queries = l2_normalize(centroids[q_clusters] + q_noise)

    q_path = os.path.join(OUT_DIR, "queries_100.npy")
    np.save(q_path, queries)

    # Exact Cosine Similarity (karena sudah L2-normalized, dot product == cosine similarity)
    sims = embeddings @ queries.T  # shape: (100000, 100)
    ground_truth = []
    for qi in range(NUM_QUERIES):
        col = sims[:, qi]
        top_idx = np.argpartition(-col, TOP_K)[:TOP_K]
        top_idx = top_idx[np.argsort(-col[top_idx])]
        ground_truth.append([f"doc_{int(idx):06d}" for idx in top_idx])

    gt_path = os.path.join(OUT_DIR, "ground_truth_top10.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"[4/4] Membuat daftar sampel {SAMPLE_OPS} ID untuk pengujian Read & Update yang adil...")
    read_ids = [f"doc_{int(i):06d}" for i in rng.choice(NUM_RECORDS, size=SAMPLE_OPS, replace=False)]
    update_ids = [f"doc_{int(i):06d}" for i in rng.choice(NUM_RECORDS, size=SAMPLE_OPS, replace=False)]

    ops_path = os.path.join(OUT_DIR, "benchmark_samples.json")
    with open(ops_path, "w", encoding="utf-8") as f:
        json.dump({"read_ids": read_ids, "update_ids": update_ids}, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"Selesai dalam {elapsed:.2f} detik!")
    print(f"File tersimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()