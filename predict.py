"""
Prediction and visualization for F1 2026 Melbourne GP.

Displays XGBoost + Monte Carlo results with confidence intervals.
Generates two charts: Win/Podium Probability (top 8) and Position Distribution (top 10).
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TEAM_COLORS = {
    "Ferrari": "#E8002D",
    "Mercedes": "#27F4D2",
    "Red Bull Racing": "#3671C6",
    "McLaren": "#FF8000",
    "Aston Martin": "#229971",
    "Alpine": "#FF87BC",
    "Williams": "#64C4FF",
    "RB": "#6692FF",
    "Kick Sauber": "#52E252",
    "Haas": "#B6BABD",
}


def predict_and_visualize(
    artifacts: dict,
    output_csv: str = "melbourne_2026_predictions.csv",
    output_chart_win: str = "melbourne_2026_win_probability.png",
    output_chart_dist: str = "melbourne_2026_position_distribution.png",
) -> pd.DataFrame:
    """Display and visualize the XGBoost + Monte Carlo prediction results."""
    result_df = artifacts["result_df"]
    mc_positions = artifacts["mc_positions"]

    # --- XGBoost only (deterministic) ---
    xgb_only = result_df.sort_values("Deterministic_Rank").reset_index(drop=True)
    print("\n  ============================================================")
    print("  2026 Australian GP — XGBoost ONLY (Deterministic)")
    print("  ============================================================")
    print(f"  {'Rank':<5s} {'Driver':<15s} {'Team':<22s} {'Pred Pos':>9s}")
    print("  " + "-" * 55)
    for i, (_, row) in enumerate(xgb_only.head(20).iterrows(), 1):
        driver = row["Driver"]
        team = row["Constructor"]
        xgb_pos = row["XGB_Predicted_Position"]
        print(f"  P{i:<3d} {driver:<15s} {team:<22s} {xgb_pos:>8.2f}")

    # --- XGBoost + Monte Carlo ---
    print("\n  ============================================================")
    print("  2026 Australian GP — XGBoost + Monte Carlo Prediction")
    print("  ============================================================")
    print(f"  {'Rank':<5s} {'Driver':<15s} {'Team':<22s} {'XGB Pred':>9s} "
          f"{'MC Mean':>8s} {'90% CI':>14s} {'Win%':>6s} {'Podium%':>8s}")
    print("  " + "-" * 92)

    for _, row in result_df.head(20).iterrows():
        rank = int(row["Predicted_Rank"])
        driver = row["Driver"]
        team = row["Constructor"]
        xgb_pos = row["XGB_Predicted_Position"]
        mean_pos = row["MC_Mean_Position"]
        p5 = row["MC_P5_Position"]
        p95 = row["MC_P95_Position"]
        win = row["Win_Probability"] * 100
        podium = row["Podium_Probability"] * 100
        ci = f"[{p5:.0f} - {p95:.0f}]"
        print(f"  P{rank:<3d} {driver:<15s} {team:<22s} {xgb_pos:>8.2f}  "
              f"{mean_pos:>7.1f}  {ci:>14s} {win:>5.1f}% {podium:>6.1f}%")

    mean_std = result_df["MC_Std"].mean()
    print(f"\n  Average position uncertainty (std): {mean_std:.2f}")
    if mean_std > 4:
        print("  HIGH UNCERTAINTY: Significant unknowns despite race weekend data.")
    elif mean_std > 2.5:
        print("  MODERATE UNCERTAINTY: Race weekend data provides signal, but upset risk remains.")
    else:
        print("  REASONABLE CONFIDENCE: Model sees clear separation between drivers.")

    export_cols = [
        "Predicted_Rank", "Driver", "Constructor",
        "XGB_Predicted_Position", "Deterministic_Rank",
        "MC_Mean_Position", "MC_Std", "MC_P5_Position", "MC_P95_Position",
        "Win_Probability", "Podium_Probability", "Points_Probability",
    ]
    available_cols = [c for c in export_cols if c in result_df.columns]
    result_df[available_cols].to_csv(output_csv, index=False)
    print(f"\n  Predictions saved to {output_csv}")

    _plot_win_probability(result_df.head(8), output_chart_win)
    _plot_position_distribution(result_df.head(10), mc_positions, output_chart_dist)

    return result_df


def _plot_win_probability(top_df: pd.DataFrame, output_path: str) -> None:
    """Bar chart: Win + Podium probability for top drivers."""
    fig, ax = plt.subplots(figsize=(12, 7))

    drivers = [f"{row['Driver']}\n({row['Constructor']})" for _, row in top_df.iterrows()]
    win_probs = top_df["Win_Probability"].values * 100
    podium_probs = top_df["Podium_Probability"].values * 100

    colors = [TEAM_COLORS.get(row["Constructor"], "#888888") for _, row in top_df.iterrows()]

    y_pos = np.arange(len(drivers))
    bar_height = 0.35

    bars_podium = ax.barh(y_pos + bar_height / 2, podium_probs, bar_height,
                          color=colors, alpha=0.35, edgecolor="white", label="Podium %")
    bars_win = ax.barh(y_pos - bar_height / 2, win_probs, bar_height,
                       color=colors, edgecolor="white", label="Win %")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(drivers, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Probability (%)", fontsize=12, fontweight="bold")
    ax.set_title(
        "2026 Australian GP — Win & Podium Probability\n"
        f"(XGBoost + {top_df.attrs.get('n_mc', 2000)} Monte Carlo Simulations)",
        fontsize=13, fontweight="bold", pad=15,
    )

    for bar, prob in zip(bars_win, win_probs):
        if prob > 0.5:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{prob:.1f}%", va="center", fontsize=9, fontweight="bold")

    for bar, prob in zip(bars_podium, podium_probs):
        if prob > 1.0:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{prob:.0f}%", va="center", fontsize=9, alpha=0.7)

    ax.set_xlim(0, max(podium_probs) * 1.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Win probability chart saved to {output_path}")


def _plot_position_distribution(
    top_df: pd.DataFrame,
    mc_positions: np.ndarray,
    output_path: str,
) -> None:
    """Box plot showing position distribution from Monte Carlo for top 10."""
    fig, ax = plt.subplots(figsize=(14, 7))

    original_indices = top_df.index.tolist()
    data_for_plot = []
    labels = []
    colors = []

    for idx, (_, row) in zip(original_indices, top_df.iterrows()):
        data_for_plot.append(mc_positions[:, idx])
        labels.append(f"{row['Driver']}\n({row['Constructor']})")
        colors.append(TEAM_COLORS.get(row["Constructor"], "#888888"))

    positions = range(1, len(data_for_plot) + 1)
    bp = ax.boxplot(
        data_for_plot, positions=positions, vert=True, widths=0.6,
        patch_artist=True, showfliers=False, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="black", markersize=5),
        medianprops=dict(color="black", linewidth=1.5),
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9, fontweight="bold", rotation=0)
    ax.set_ylabel("Predicted Finishing Position", fontsize=12, fontweight="bold")
    ax.set_title(
        "2026 Australian GP — Position Distribution (Monte Carlo Simulations)\n"
        "Wider boxes = higher uncertainty",
        fontsize=13, fontweight="bold", pad=15,
    )

    ax.set_ylim(0.5, 20.5)
    ax.invert_yaxis()
    ax.axhline(y=3.5, color="gold", linestyle="--", alpha=0.5, label="Podium cutoff")
    ax.axhline(y=10.5, color="gray", linestyle="--", alpha=0.5, label="Points cutoff")
    ax.legend(loc="lower right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Position distribution chart saved to {output_path}")


if __name__ == "__main__":
    artifacts = joblib.load("model.joblib")
    predict_and_visualize(artifacts)
