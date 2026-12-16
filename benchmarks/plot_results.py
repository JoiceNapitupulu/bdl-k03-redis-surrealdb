"""
Menghitung mean ± simpangan baku dari hasil benchmark Redis dan SurrealDB,
lalu membuat grafik 300 DPI dan summary.csv di results/.
Pemakaian: python benchmarks/plot_results.py
"""
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "results", "raw")
CHART_DIR = os.path.join(BASE_DIR, "results", "charts")
SUMMARY_PATH = os.path.join(BASE_DIR, "results", "summary.csv")

DBS = ["redis", "surrealdb"]
DB_LABEL = {"redis": "Redis 8.12.2", "surrealdb": "SurrealDB v4.1.0"}
COLORS = {"redis": "#DC382D", "surrealdb": "#7B2CBF"}

METRICS = ["read_by_key_1k", "filter_aggregation", "update_1k", "vector_search_top10"]
METRIC_LABEL = {
    "read_by_key_1k": "Read by Key",
    "filter_aggregation": "Filter & Aggregation",
    "update_1k": "Update",
    "vector_search_top10": "Vector Search Top-10",
}


def load_runs():
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*_run*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        runs[data["database"]].append(data)
    return runs


def mean_std(values):
    arr = np.array(values, dtype=float)
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return float(arr.mean()), float(std)


def summarize(runs):
    summary = {}
    for db in DBS:
        if db not in runs:
            continue
        rs = runs[db]
        s = {
            "n_runs": len(rs),
            "version": rs[0]["version"],
            "bulk_total_sec": mean_std([r["metrics"]["bulk_insert_100k"]["total_sec"] for r in rs]),
            "bulk_throughput": mean_std([r["metrics"]["bulk_insert_100k"]["throughput_ops_sec"] for r in rs]),
            "recall_at_10": mean_std([r["metrics"]["vector_search_top10"]["recall_at_10"] for r in rs]),
            "memory_mb": mean_std([r["resources"]["memory_mb"] for r in rs]),
            "storage_mb": mean_std([r["resources"]["storage_mb"] for r in rs]),
        }
        for m in METRICS:
            for k in ["throughput_ops_sec", "mean_ms", "p95_ms", "p99_ms"]:
                s[f"{m}.{k}"] = mean_std([r["metrics"][m][k] for r in rs])
        summary[db] = s
    return summary


def print_and_save_csv(summary):
    keys = [k for k in next(iter(summary.values())) if k not in ("n_runs", "version")]
    print(f"{'Metrik':<40}" + "".join(f"{db:>28}" for db in summary))
    for k in keys:
        row = f"{k:<40}"
        for db in summary:
            mean, std = summary[db][k]
            row += f"{mean:>18.3f} ± {std:<7.3f}"
        print(row)

    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["metrik"]
        for db in summary:
            header += [f"{db}_mean", f"{db}_std"]
        w.writerow(header)
        for k in keys:
            row = [k]
            for db in summary:
                row += [round(summary[db][k][0], 4), round(summary[db][k][1], 4)]
            w.writerow(row)


def grouped_bars(ax, categories, series, title, ylabel, log=False, fmt="{:,.2f}", ylim=None):
    """series: dict db -> list of (mean, std), satu entri per kategori."""
    x = np.arange(len(categories))
    n = len(series)
    w = 0.8 / n
    for i, (db, vals) in enumerate(series.items()):
        means = [v[0] for v in vals]
        stds = [v[1] for v in vals]
        pos = x + (i - (n - 1) / 2) * w
        bars = ax.bar(pos, means, w, yerr=stds, capsize=4,
                      color=COLORS[db], label=DB_LABEL[db])
        for b, m in zip(bars, means):
            ax.annotate(fmt.format(m), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()


def make_charts(summary):
    os.makedirs(CHART_DIR, exist_ok=True)
    dbs = [d for d in DBS if d in summary]
    metric_names = [METRIC_LABEL[m] for m in METRICS]

    # 1. Latency rata-rata (skala log)
    fig, ax = plt.subplots(figsize=(10, 5))
    grouped_bars(ax, metric_names,
                 {d: [summary[d][f"{m}.mean_ms"] for m in METRICS] for d in dbs},
                 "Mean Latency per Operation", "Mean latency (ms, log scale)", log=True)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "latency_mean.png"), dpi=300)
    plt.close(fig)

    # 2. P95 dan P99 (skala log)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, pkey, title in zip(axes, ["p95_ms", "p99_ms"], ["P95 Latency (ms)", "P99 Latency (ms)"]):
        grouped_bars(ax, metric_names,
                     {d: [summary[d][f"{m}.{pkey}"] for m in METRICS] for d in dbs},
                     title, "Latency (ms, log scale)", log=True)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "latency_p95_p99.png"), dpi=300)
    plt.close(fig)

    # 3. Throughput (skala log)
    fig, ax = plt.subplots(figsize=(11, 5))
    cats = ["Bulk Insert"] + metric_names
    grouped_bars(ax, cats,
                 {d: [summary[d]["bulk_throughput"]] +
                     [summary[d][f"{m}.throughput_ops_sec"] for m in METRICS] for d in dbs},
                 "Throughput", "Operations per second (log scale)", log=True, fmt="{:,.1f}")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "throughput.png"), dpi=300)
    plt.close(fig)

    # 4. Recall@10 dan Bulk Insert Total Time berdampingan
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    grouped_bars(axes[0], ["Vector Search Top-10"],
                 {d: [summary[d]["recall_at_10"]] for d in dbs},
                 "Recall@10", "Recall@10", fmt="{:.3f}", ylim=(0, 1))
    grouped_bars(axes[1], ["Bulk Insert 100k (incl. HNSW index)"],
                 {d: [summary[d]["bulk_total_sec"]] for d in dbs},
                 "Bulk Insert Total Time (s)", "Total time (s)", fmt="{:,.1f}")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "recall_bulk.png"), dpi=300)
    plt.close(fig)

    # 5. Memori dan storage
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    grouped_bars(axes[0], ["Memory Usage"],
                 {d: [summary[d]["memory_mb"]] for d in dbs},
                 "Memory Usage (MiB)", "MiB", fmt="{:,.1f}")
    grouped_bars(axes[1], ["Storage"],
                 {d: [summary[d]["storage_mb"]] for d in dbs},
                 "Storage Size (MiB)", "MiB", fmt="{:,.1f}")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "resources.png"), dpi=300)
    plt.close(fig)


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit(f"Tidak ada file hasil di {RAW_DIR}")
    summary = summarize(runs)
    for db in summary:
        print(f"{db}: {summary[db]['n_runs']} run, versi {summary[db]['version']}")
    print()
    print_and_save_csv(summary)
    make_charts(summary)
    print(f"\nGrafik tersimpan di: {CHART_DIR}")
    print(f"Ringkasan tersimpan di: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()