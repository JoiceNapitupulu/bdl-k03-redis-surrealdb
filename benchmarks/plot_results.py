"""
Menghitung mean ± simpangan baku dari hasil benchmark Redis dan SurrealDB,
lalu membuat grafik 300 DPI di results/charts/.
Pemakaian: python benchmarks/plot_results.py
"""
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

LATENCY_METRICS = ["read_by_key_1k", "filter_aggregation", "update_1k", "vector_search_top10"]
DBS = ["redis", "surrealdb"]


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
        s = {}
        m = runs[db][0]["metrics"]
        s["bulk_total_sec"] = mean_std([r["metrics"]["bulk_insert_100k"]["total_sec"] for r in runs[db]])
        s["bulk_throughput"] = mean_std([r["metrics"]["bulk_insert_100k"]["throughput_ops_sec"] for r in runs[db]])
        for metric in LATENCY_METRICS:
            for key in ["throughput_ops_sec", "mean_ms", "p95_ms", "p99_ms"]:
                s[f"{metric}.{key}"] = mean_std([r["metrics"][metric][key] for r in runs[db]])
        s["recall_at_10"] = mean_std([r["metrics"]["vector_search_top10"]["recall_at_10"] for r in runs[db]])
        s["memory_mb"] = mean_std([r["resources"]["memory_mb"] for r in runs[db]])
        s["storage_mb"] = mean_std([r["resources"]["storage_mb"] for r in runs[db]])
        s["n_runs"] = len(runs[db])
        s["version"] = m and runs[db][0]["version"]
        summary[db] = s
    return summary


def print_table(summary):
    print(f"{'Metrik':<40}" + "".join(f"{db:>28}" for db in summary))
    keys = [k for k in next(iter(summary.values())) if k not in ("n_runs", "version")]
    for k in keys:
        row = f"{k:<40}"
        for db in summary:
            mean, std = summary[db][k]
            row += f"{mean:>18.3f} ± {std:<7.3f}"
        print(row)


def bar_with_err(ax, labels, means, stds, title, ylabel):
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=5, color=["#4C72B0", "#DD8452"][:len(labels)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.5)


def make_charts(summary):
    os.makedirs(CHART_DIR, exist_ok=True)
    dbs = list(summary.keys())

    # 1. Latency rata-rata per operasi
    fig, axes = plt.subplots(1, len(LATENCY_METRICS), figsize=(16, 4.5))
    for ax, metric in zip(axes, LATENCY_METRICS):
        bar_with_err(
            ax, dbs,
            [summary[d][f"{metric}.mean_ms"][0] for d in dbs],
            [summary[d][f"{metric}.mean_ms"][1] for d in dbs],
            metric, "mean latency (ms)",
        )
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "latency_mean.png"), dpi=300)
    plt.close(fig)

    # 2. p95 dan p99
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, pkey in zip(axes, ["p95_ms", "p99_ms"]):
        x = np.arange(len(LATENCY_METRICS))
        w = 0.35
        for i, d in enumerate(dbs):
            means = [summary[d][f"{m}.{pkey}"][0] for m in LATENCY_METRICS]
            stds = [summary[d][f"{m}.{pkey}"][1] for m in LATENCY_METRICS]
            ax.bar(x + (i - 0.5) * w, means, w, yerr=stds, capsize=4, label=d)
        ax.set_xticks(x)
        ax.set_xticklabels(LATENCY_METRICS, rotation=20, ha="right")
        ax.set_title(pkey)
        ax.set_ylabel("latency (ms)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "latency_p95_p99.png"), dpi=300)
    plt.close(fig)

    # 3. Throughput
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(LATENCY_METRICS) + 1)
    w = 0.35
    labels = ["bulk_insert_100k"] + LATENCY_METRICS
    for i, d in enumerate(dbs):
        means = [summary[d]["bulk_throughput"][0]] + [summary[d][f"{m}.throughput_ops_sec"][0] for m in LATENCY_METRICS]
        stds = [summary[d]["bulk_throughput"][1]] + [summary[d][f"{m}.throughput_ops_sec"][1] for m in LATENCY_METRICS]
        ax.bar(x + (i - 0.5) * w, means, w, yerr=stds, capsize=4, label=d)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("throughput (ops/s)")
    ax.set_ylabel("ops/s")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "throughput.png"), dpi=300)
    plt.close(fig)

    # 4. Memori dan storage
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    bar_with_err(axes[0], dbs, [summary[d]["memory_mb"][0] for d in dbs],
                 [summary[d]["memory_mb"][1] for d in dbs], "memory", "MB")
    bar_with_err(axes[1], dbs, [summary[d]["storage_mb"][0] for d in dbs],
                 [summary[d]["storage_mb"][1] for d in dbs], "storage", "MB")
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
    print_table(summary)
    make_charts(summary)
    print(f"\nGrafik tersimpan di: {CHART_DIR}")


if __name__ == "__main__":
    main()