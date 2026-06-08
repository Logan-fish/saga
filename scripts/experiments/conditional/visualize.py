"""Visualize conditional scheduling experiment results.

Reads results.csv and summary_by_ctg.csv from one or more run folders and
generates charts into a visualizations/ directory.

Charts are saved under:
    visualizations/<timestamp>/
        trace_level/      — per-trace breakdowns from results.csv
        ctg_level/        — per-CTG aggregates from summary_by_ctg.csv
        expected_value/   — expected-value decomposition charts
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

thisdir = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_runs(run_dirs: List[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and concatenate results.csv and summary_by_ctg.csv from runs."""
    results_frames = []
    summary_frames = []

    for run_dir in run_dirs:
        run_name = run_dir.name
        r_path = run_dir / "results.csv"
        s_path = run_dir / "summary_by_ctg.csv"

        if r_path.exists():
            df = pd.read_csv(r_path)
            df["run"] = run_name
            results_frames.append(df)
        if s_path.exists():
            df = pd.read_csv(s_path)
            df["run"] = run_name
            summary_frames.append(df)

    results = pd.concat(results_frames, ignore_index=True) if results_frames else pd.DataFrame()
    summary = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    return results, summary


# ---------------------------------------------------------------------------
# Trace-level charts (from results.csv)
# ---------------------------------------------------------------------------

def plot_online_vs_offline_scatter(df: pd.DataFrame, out_dir: Path) -> None:
    """Scatter: trace_ctg_makespan (online) vs trace_standalone_makespan (offline).

    Points above the diagonal mean the CTG approach is slower for that trace.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    heuristics = df["heuristic"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(heuristics), 1)))

    for heur, color in zip(heuristics, colors):
        sub = df[df["heuristic"] == heur]
        ax.scatter(
            sub["trace_standalone_makespan"],
            sub["trace_ctg_makespan"],
            label=heur, alpha=0.7, color=color, edgecolors="black", linewidths=0.3,
        )

    lims = [0, max(df["trace_ctg_makespan"].max(), df["trace_standalone_makespan"].max()) * 1.1]
    ax.plot(lims, lims, "k--", alpha=0.4, label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Standalone (offline) makespan")
    ax.set_ylabel("CTG (online) makespan")
    ax.set_title("Online vs Offline Makespan per Trace")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "online_vs_offline_scatter.pdf")
    plt.close(fig)


def plot_ratio_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    """Histogram of trace_ratio_standalone_over_ctg across all traces."""
    fig, ax = plt.subplots(figsize=(10, 5))
    heuristics = df["heuristic"].unique()

    for heur in heuristics:
        sub = df[df["heuristic"] == heur]
        ax.hist(
            sub["trace_ratio_standalone_over_ctg"],
            bins=20, alpha=0.5, label=heur, edgecolor="black",
        )

    ax.axvline(x=1.0, color="red", linestyle="--", alpha=0.6, label="ratio = 1.0")
    ax.set_xlabel("Standalone / CTG ratio")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Standalone-over-CTG Ratio per Trace")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "ratio_distribution.pdf")
    plt.close(fig)


def plot_ratio_by_heuristic_boxplot(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot: trace ratio grouped by heuristic."""
    fig, ax = plt.subplots(figsize=(10, 5))
    heuristics = sorted(df["heuristic"].unique())
    data = [df[df["heuristic"] == h]["trace_ratio_standalone_over_ctg"].dropna() for h in heuristics]

    bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
    ax.set_ylabel("Standalone / CTG ratio")
    ax.set_title("Trace Ratio by Heuristic")
    fig.tight_layout()
    fig.savefig(out_dir / "ratio_by_heuristic_boxplot.pdf")
    plt.close(fig)


def plot_ratio_by_network_boxplot(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot: trace ratio grouped by network."""
    fig, ax = plt.subplots(figsize=(10, 5))
    networks = sorted(df["network"].unique())
    data = [df[df["network"] == n]["trace_ratio_standalone_over_ctg"].dropna() for n in networks]

    bp = ax.boxplot(data, tick_labels=networks, patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(networks)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
    ax.set_ylabel("Standalone / CTG ratio")
    ax.set_title("Trace Ratio by Network")
    fig.tight_layout()
    fig.savefig(out_dir / "ratio_by_network_boxplot.pdf")
    plt.close(fig)


def plot_gap_by_ctg(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot: trace_gap distribution per heuristic (aggregated when data is large)."""
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(12, 5))
    heuristics = sorted(df["heuristic"].unique())
    data = [df[df["heuristic"] == h]["trace_gap"].dropna() for h in heuristics]

    bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(y=0, color="red", linestyle="--", alpha=0.4)
    ax.set_ylabel("Gap (CTG - Standalone)")
    ax.set_title("Trace Gap Distribution by Heuristic")
    fig.tight_layout()
    fig.savefig(out_dir / "gap_by_heuristic_boxplot.pdf")
    plt.close(fig)


def plot_probability_vs_gap(df: pd.DataFrame, out_dir: Path) -> None:
    """Scatter: trace probability vs trace gap — does probability correlate?"""
    fig, ax = plt.subplots(figsize=(8, 6))
    heuristics = df["heuristic"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(heuristics), 1)))

    for heur, color in zip(heuristics, colors):
        sub = df[df["heuristic"] == heur]
        ax.scatter(
            sub["trace_probability"], sub["trace_gap"],
            label=heur, alpha=0.7, color=color, edgecolors="black", linewidths=0.3,
        )

    ax.axhline(y=0, color="red", linestyle="--", alpha=0.4)
    ax.set_xlabel("Trace probability")
    ax.set_ylabel("Gap (CTG - Standalone)")
    ax.set_title("Trace Probability vs Gap")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "probability_vs_gap.pdf")
    plt.close(fig)


def generate_trace_charts(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("  No trace-level data to plot.")
        return

    plot_online_vs_offline_scatter(df, out_dir)
    plot_ratio_distribution(df, out_dir)
    plot_ratio_by_heuristic_boxplot(df, out_dir)
    plot_ratio_by_network_boxplot(df, out_dir)
    plot_gap_by_ctg(df, out_dir)
    plot_probability_vs_gap(df, out_dir)
    print(f"  Trace-level charts saved to {out_dir}")


# ---------------------------------------------------------------------------
# Expected-value breakdown charts (from results.csv, one plot per CTG)
# ---------------------------------------------------------------------------

def _compute_weighted_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Add weighted_contribution column: (online / offline) * P(trace)."""
    df = df.copy()
    df["weighted_contribution"] = (
        df["trace_ctg_makespan"] / df["trace_standalone_makespan"].clip(lower=1e-9)
    ) * df["trace_probability"]
    return df


def plot_stacked_weighted_contributions(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot of per-trace weighted contributions, grouped by heuristic.
    Shows spread of individual trace impacts on expected ratio.
    """
    df = _compute_weighted_ratio(df)

    fig, ax = plt.subplots(figsize=(10, 5))
    heuristics = sorted(df["heuristic"].unique())
    data = [df[df["heuristic"] == h]["weighted_contribution"].dropna() for h in heuristics]

    bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel("Weighted contribution (ratio × probability)")
    ax.set_title("Per-Trace Weighted Contribution by Heuristic")
    fig.tight_layout()
    fig.savefig(out_dir / "weighted_contributions_boxplot.pdf")
    plt.close(fig)


def plot_bubble_probability_ratio(df: pd.DataFrame, out_dir: Path) -> None:
    """Bubble chart: x = trace probability, y = online/offline ratio,
    bubble size = weighted contribution. Big bubbles top-right = impactful penalties.
    """
    df = _compute_weighted_ratio(df)
    df["ratio"] = df["trace_ctg_makespan"] / df["trace_standalone_makespan"].clip(lower=1e-9)

    fig, ax = plt.subplots(figsize=(10, 7))
    heuristics = df["heuristic"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(heuristics), 1)))

    for heur, color in zip(heuristics, colors):
        sub = df[df["heuristic"] == heur]
        sizes = sub["weighted_contribution"].abs() * 800 + 20
        ax.scatter(
            sub["trace_probability"], sub["ratio"],
            s=sizes, label=heur, alpha=0.6, color=color,
            edgecolors="black", linewidths=0.4,
        )

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Trace probability")
    ax.set_ylabel("Online / Offline ratio")
    ax.set_title("Bubble Chart: Probability × Ratio (size = weighted contribution)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "bubble_probability_ratio.pdf")
    plt.close(fig)


def plot_expected_vs_mean_ratio(df: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    """Scatter: expected_ratio vs mean_ratio per CTG, colored by heuristic.
    Shows how probability weighting shifts the conclusion vs naive averaging.
    """
    if summary.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    heuristics = sorted(summary["heuristic"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))

    for heur, color in zip(heuristics, colors):
        sub = summary[summary["heuristic"] == heur]
        ax.scatter(
            sub["mean_ratio"], sub["expected_ratio"],
            label=heur, alpha=0.4, color=color, edgecolors="black", linewidths=0.2, s=20,
        )

    lims = [
        min(summary["mean_ratio"].min(), summary["expected_ratio"].min()) * 0.95,
        max(summary["mean_ratio"].max(), summary["expected_ratio"].max()) * 1.05,
    ]
    ax.plot(lims, lims, "k--", alpha=0.4, label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Mean ratio (unweighted)")
    ax.set_ylabel("Expected ratio (prob-weighted)")
    ax.set_title("Expected vs Mean Ratio per CTG")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "expected_vs_mean_ratio.pdf")
    plt.close(fig)


def plot_cumulative_expected_value(df: pd.DataFrame, out_dir: Path) -> None:
    """Histogram of expected ratios (sum of weighted_contribution per CTG)
    by heuristic. Shows how expected values are distributed across CTG instances.
    """
    df = _compute_weighted_ratio(df)
    ev_per_ctg = (
        df.groupby(["heuristic", "network", "ctg_id"])["weighted_contribution"]
        .sum()
        .reset_index()
        .rename(columns={"weighted_contribution": "expected_ratio"})
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    heuristics = sorted(ev_per_ctg["heuristic"].unique())

    for heur in heuristics:
        sub = ev_per_ctg[ev_per_ctg["heuristic"] == heur]
        ax.hist(sub["expected_ratio"], bins=25, alpha=0.5, label=heur, edgecolor="black")

    ax.axvline(x=1.0, color="red", linestyle="--", alpha=0.6, label="ratio = 1.0")
    ax.set_xlabel("Expected ratio (sum of weighted contributions)")
    ax.set_ylabel("Count (CTG instances)")
    ax.set_title("Distribution of Expected Ratio by Heuristic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "expected_ratio_distribution.pdf")
    plt.close(fig)


def generate_expected_value_charts(
    results: pd.DataFrame, summary: pd.DataFrame, out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if results.empty:
        print("  No data for expected-value charts.")
        return

    plot_stacked_weighted_contributions(results, out_dir)
    plot_bubble_probability_ratio(results, out_dir)
    plot_expected_vs_mean_ratio(results, summary, out_dir)
    plot_cumulative_expected_value(results, out_dir)
    print(f"  Expected-value charts saved to {out_dir}")


# ---------------------------------------------------------------------------
# CTG-level charts (from summary_by_ctg.csv)
# ---------------------------------------------------------------------------

def plot_expected_ratio_by_ctg(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot: expected_ratio distribution per heuristic, faceted by network."""
    networks = sorted(df["network"].unique())
    heuristics = sorted(df["heuristic"].unique())
    n_nets = len(networks)

    fig, axes = plt.subplots(1, n_nets, figsize=(5 * n_nets, 5), squeeze=False)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))

    for col, net in enumerate(networks):
        ax = axes[0, col]
        sub = df[df["network"] == net]
        data = [sub[sub["heuristic"] == h]["expected_ratio"].dropna() for h in heuristics]
        bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
        ax.set_title(f"Network: {net}")
        ax.set_ylabel("Expected ratio (online/offline)")

    fig.suptitle("Expected Ratio by Heuristic per Network")
    fig.tight_layout()
    fig.savefig(out_dir / "expected_ratio_by_ctg.pdf")
    plt.close(fig)


def plot_expected_makespan_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bars: mean expected online vs offline makespan per (heuristic, network)."""
    agg = df.groupby(["heuristic", "network"]).agg(
        online=("expected_online_makespan", "mean"),
        offline=("expected_offline_makespan", "mean"),
    ).reset_index()

    groups = [f"{row.heuristic}\n{row.network}" for _, row in agg.iterrows()]
    x = np.arange(len(groups))
    w = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(groups) * 0.8), 5))
    ax.bar(x - w / 2, agg["online"], w, label="Expected Online (CTG)", edgecolor="black", linewidth=0.3)
    ax.bar(x + w / 2, agg["offline"], w, label="Expected Offline (Standalone)", edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("Mean expected makespan")
    ax.set_title("Mean Expected Online vs Offline Makespan")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "expected_makespan_comparison.pdf")
    plt.close(fig)


def plot_mean_gap_by_ctg(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot: mean_gap distribution per heuristic, faceted by network."""
    networks = sorted(df["network"].unique())
    heuristics = sorted(df["heuristic"].unique())
    n_nets = len(networks)

    fig, axes = plt.subplots(1, n_nets, figsize=(5 * n_nets, 5), squeeze=False)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))

    for col, net in enumerate(networks):
        ax = axes[0, col]
        sub = df[df["network"] == net]
        data = [sub[sub["heuristic"] == h]["mean_gap"].dropna() for h in heuristics]
        bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.axhline(y=0, color="red", linestyle="--", alpha=0.4)
        ax.set_title(f"Network: {net}")
        ax.set_ylabel("Mean gap (CTG - Standalone)")

    fig.suptitle("Mean Gap by Heuristic per Network")
    fig.tight_layout()
    fig.savefig(out_dir / "mean_gap_by_ctg.pdf")
    plt.close(fig)


def plot_expected_ratio_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap: heuristic × network with mean expected_ratio as color."""
    heuristics = sorted(df["heuristic"].unique())
    networks = sorted(df["network"].unique())

    matrix = np.full((len(heuristics), len(networks)), np.nan)
    for i, heur in enumerate(heuristics):
        for j, net in enumerate(networks):
            sub = df[(df["heuristic"] == heur) & (df["network"] == net)]
            if len(sub):
                matrix[i, j] = sub["expected_ratio"].mean()

    fig, ax = plt.subplots(figsize=(max(6, len(networks) * 2), max(4, len(heuristics) * 0.8)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn_r", vmin=0.8, vmax=1.5)
    ax.set_xticks(range(len(networks)))
    ax.set_xticklabels(networks, fontsize=10)
    ax.set_yticks(range(len(heuristics)))
    ax.set_yticklabels(heuristics)

    for i in range(len(heuristics)):
        for j in range(len(networks)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.4f}", ha="center", va="center", fontsize=10)

    fig.colorbar(im, ax=ax, label="Mean expected ratio (online/offline)")
    ax.set_title("Mean Expected Ratio: Heuristic × Network")
    fig.tight_layout()
    fig.savefig(out_dir / "expected_ratio_heatmap.pdf")
    plt.close(fig)


def plot_expected_makespan_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot of expected_online_makespan distribution per heuristic,
    faceted by network. Shows spread and outliers, not just the mean.
    """
    networks = sorted(df["network"].unique())
    heuristics = sorted(df["heuristic"].unique())
    n_nets = len(networks)

    fig, axes = plt.subplots(1, n_nets, figsize=(5 * n_nets, 5), squeeze=False)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))

    for col, net in enumerate(networks):
        ax = axes[0, col]
        sub = df[df["network"] == net]
        data = [sub[sub["heuristic"] == h]["expected_online_makespan"].dropna() for h in heuristics]
        bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(f"Network: {net}")
        ax.set_ylabel("Expected online makespan")

    fig.suptitle("Expected Online Makespan Distribution by Heuristic per Network")
    fig.tight_layout()
    fig.savefig(out_dir / "expected_makespan_distribution.pdf")
    plt.close(fig)


def plot_win_rates(df: pd.DataFrame, out_dir: Path) -> None:
    """Strict win rate: a heuristic only "wins" a CTG if it is the *sole*
    minimum (no ties).  This excludes the many CTGs where all heuristics
    produce identical makespans, exposing real differentiation.
    A subtitle reports how many CTGs were excluded due to ties.
    """
    networks = sorted(df["network"].unique())
    heuristics = sorted(df["heuristic"].unique())
    n_nets = len(networks)

    fig, axes = plt.subplots(1, n_nets, figsize=(5 * n_nets, 5), squeeze=False)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))

    for col, net in enumerate(networks):
        ax = axes[0, col]
        sub = df[df["network"] == net]

        pivoted = sub.pivot_table(
            index="ctg_id", columns="heuristic", values="expected_online_makespan"
        )
        if pivoted.empty:
            continue

        total = len(pivoted)
        row_min = pivoted.min(axis=1)
        is_winner = pivoted.eq(row_min, axis=0)
        n_winners_per_row = is_winner.sum(axis=1)

        sole_winner_rows = n_winners_per_row == 1
        strict_wins = is_winner[sole_winner_rows].sum(axis=0)
        n_strict = sole_winner_rows.sum()
        n_tied = total - n_strict

        win_pct = (strict_wins / max(n_strict, 1)) * 100
        ordered = [win_pct.get(h, 0.0) for h in heuristics]
        bars = ax.bar(heuristics, ordered, color=colors, edgecolor="black", linewidth=0.3)
        for bar, val in zip(bars, ordered):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
            )

        ax.set_ylim(0, max(ordered + [10]) * 1.2)
        ax.set_title(
            f"Network: {net}\n"
            f"{n_strict} strict winners / {total} CTGs "
            f"({100*n_tied/total:.0f}% tied, excluded)"
        )
        ax.set_ylabel("Strict win rate (% of differentiated CTGs)")

    fig.suptitle("Strict Heuristic Win Rates (excludes CTGs where heuristics tied)")
    fig.tight_layout()
    fig.savefig(out_dir / "win_rates.pdf")
    plt.close(fig)


def plot_expected_ratio_by_heuristic_boxplot(df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot: expected_ratio distribution by heuristic across all CTGs."""
    fig, ax = plt.subplots(figsize=(10, 5))
    heuristics = sorted(df["heuristic"].unique())
    data = [df[df["heuristic"] == h]["expected_ratio"].dropna() for h in heuristics]

    bp = ax.boxplot(data, tick_labels=heuristics, patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(heuristics)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
    ax.set_ylabel("Expected ratio (online/offline)")
    ax.set_title("Expected Ratio by Heuristic")
    fig.tight_layout()
    fig.savefig(out_dir / "expected_ratio_by_heuristic_boxplot.pdf")
    plt.close(fig)


def generate_ctg_charts(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("  No CTG-level data to plot.")
        return

    plot_expected_ratio_by_ctg(df, out_dir)
    plot_expected_makespan_comparison(df, out_dir)
    plot_expected_makespan_distribution(df, out_dir)
    plot_win_rates(df, out_dir)
    plot_mean_gap_by_ctg(df, out_dir)
    plot_expected_ratio_heatmap(df, out_dir)
    plot_expected_ratio_by_heuristic_boxplot(df, out_dir)
    print(f"  CTG-level charts saved to {out_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def visualize(run_dirs: List[Path]) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    viz_root = thisdir / "visualizations" / ts
    viz_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {len(run_dirs)} run(s) ...")
    results, summary = load_runs(run_dirs)

    print(f"  results.csv rows: {len(results)}")
    print(f"  summary_by_ctg.csv rows: {len(summary)}")

    generate_trace_charts(results, viz_root / "trace_level")
    generate_ctg_charts(summary, viz_root / "ctg_level")
    generate_expected_value_charts(results, summary, viz_root / "expected_value")

    print(f"\nAll visualizations saved to {viz_root}")


def main():
    # Single run
    #visualize([Path("runs/2026-04-29T024010Z_seed44")])

    # Multiple runs (results are concatenated)
    #visualize([
    #    Path("runs/2026-04-29T032545Z_seed47"),
    #    Path("runs/2026-04-29T024010Z_seed44"),
    #])

    # All runs
    visualize([p for p in Path("runs").iterdir() if p.is_dir()])


if __name__ == "__main__":
    main()
