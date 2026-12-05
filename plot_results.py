"""
Turns nq_results.csv into the charts for the report: EM, F1, retrieval hit
rate, and latency against K, plus a combined quality-vs-cost chart.

Error bars are 95% confidence intervals on the mean, not raw standard
deviation -- std tells you how much individual questions varied, a CI tells
you how precisely you've pinned down the average. For arguing "K=3 beats
K=1" you want the CI, not the spread.

Usage:
    python plot_results.py nq_results.csv
"""

import sys
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def load_results(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "k": int(row["k"]),
                "em": float(row["em"]),
                "f1": float(row["f1"]),
                "latency_sec": float(row["latency_sec"]),
                "retrieval_hit": float(row.get("retrieval_hit", 0) or 0),
                "truncated": float(row.get("truncated", 0) or 0),
            })
    return rows


def confidence_interval_95(values):
    values = np.array(values)
    n = len(values)
    if n < 2:
        return 0.0
    sem = np.std(values, ddof=1) / np.sqrt(n)
    return 1.96 * sem


def summarize(rows):
    by_k = defaultdict(lambda: {"em": [], "f1": [], "latency_sec": [], "retrieval_hit": []})
    for row in rows:
        by_k[row["k"]]["em"].append(row["em"])
        by_k[row["k"]]["f1"].append(row["f1"])
        by_k[row["k"]]["latency_sec"].append(row["latency_sec"])
        by_k[row["k"]]["retrieval_hit"].append(row["retrieval_hit"])

    k_values = sorted(by_k.keys())
    summary = {"k": k_values}
    for metric in ("em", "f1", "latency_sec", "retrieval_hit"):
        summary[f"{metric}_mean"] = [np.mean(by_k[k][metric]) for k in k_values]
        summary[f"{metric}_ci95"] = [confidence_interval_95(by_k[k][metric]) for k in k_values]
    return summary


plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def plot_metric_vs_k(summary, metric, ylabel, title, color, filename, as_percent=False):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    means = summary[f"{metric}_mean"]
    cis = summary[f"{metric}_ci95"]
    if as_percent:
        means = [m * 100 for m in means]
        cis = [c * 100 for c in cis]
    ax.errorbar(summary["k"], means, yerr=cis, marker="o", markersize=8,
                linewidth=2, capsize=5, color=color)
    ax.set_xlabel("Retrieval depth (K)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n(error bars: 95% CI on the mean)")
    ax.set_xticks(summary["k"])
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"saved {filename}")


def plot_tradeoff(summary, filename):
    fig, ax1 = plt.subplots(figsize=(7, 5))

    color_quality = "#3B5BDB"
    color_cost = "#c92a2a"

    ax1.set_xlabel("Retrieval depth (K)  [K=0 = closed-book]")
    ax1.set_ylabel("F1 score", color=color_quality)
    ax1.plot(summary["k"], summary["f1_mean"], marker="o", markersize=8,
              linewidth=2, color=color_quality, label="F1")
    ax1.tick_params(axis="y", labelcolor=color_quality)
    ax1.set_xticks(summary["k"])

    ax2 = ax1.twinx()
    ax2.set_ylabel("Latency (s/question)", color=color_cost)
    ax2.plot(summary["k"], summary["latency_sec_mean"], marker="s", markersize=8,
              linewidth=2, linestyle="--", color=color_cost, label="Latency")
    ax2.tick_params(axis="y", labelcolor=color_cost)

    fig.suptitle("Answer quality vs. latency across K")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"saved {filename}")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "nq_results.csv"
    print(f"loading {csv_path}")
    rows = load_results(csv_path)
    summary = summarize(rows)

    print(f"\n{'K':>4} | {'EM':>16} | {'F1':>16} | {'hit rate':>8} | {'latency (s)':>16}")
    for i, k in enumerate(summary["k"]):
        print(f"{k:>4} | {summary['em_mean'][i]:.3f}+/-{summary['em_ci95'][i]:.3f} | "
              f"{summary['f1_mean'][i]:.3f}+/-{summary['f1_ci95'][i]:.3f} | "
              f"{summary['retrieval_hit_mean'][i]:>8.3f} | "
              f"{summary['latency_sec_mean'][i]:.2f}+/-{summary['latency_sec_ci95'][i]:.2f}")

    plot_metric_vs_k(summary, "em", "Exact Match (%)", "Exact Match vs K",
                      "#2f9e44", "em_vs_k.png", as_percent=True)
    plot_metric_vs_k(summary, "f1", "F1 Score", "F1 vs K",
                      "#3B5BDB", "f1_vs_k.png")
    plot_metric_vs_k(summary, "retrieval_hit", "Retrieval Hit Rate (%)",
                      "Retrieval Hit Rate vs K", "#6741d9", "retrieval_hit_vs_k.png",
                      as_percent=True)
    plot_metric_vs_k(summary, "latency_sec", "Latency (s/question)",
                      "Latency vs K", "#c92a2a", "latency_vs_k.png")
    plot_tradeoff(summary, "tradeoff_f1_latency.png")

    print("\ndone -- 5 PNGs saved")
