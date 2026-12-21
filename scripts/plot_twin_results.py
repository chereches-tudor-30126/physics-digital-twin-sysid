#!/usr/bin/env python3
"""
Generate 300-DPI portfolio figures in docs/figures/ from the CSV artifacts
produced by the C++ `twin_benchmark` executable.

Figures generated:
  1. solver_multitimescale.png       - Adaptive ODE23 vs. fixed-step RK4 RHS evals
  2. chirp_notch_and_quartercar.png  - Chirp frequency sweeps vs. analytical Bode
  3. dc_motor_mimo_rls.png           - MIMO DC motor + online RLS T_ld & R_a tracking
  4. coupled_tanks_sysid.png         - Coupled tanks trajectories + polynomial SysID
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_csv_columns(path: Path) -> Dict[str, List[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Expected benchmark CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        cols: Dict[str, List[str]] = {field: [] for field in (reader.fieldnames or [])}
        for row in reader:
            for key, val in row.items():
                cols[key].append(val)
    return cols


def to_float_array(values: List[str]) -> np.ndarray:
    return np.asarray([float(v) for v in values], dtype=float)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
        }
    )


def plot_multitimescale(csv_dir: Path, fig_dir: Path) -> None:
    cols = load_csv_columns(csv_dir / "multitimescale_benchmark.csv")
    scenarios: List[str] = []
    for s in cols["scenario"]:
        if s not in scenarios:
            scenarios.append(s)

    ode23_evals = []
    rk4_evals = []
    for sc in scenarios:
        e23 = 0.0
        erk = 0.0
        for s_val, solver, evals in zip(
            cols["scenario"], cols["solver"], cols["rhs_evals"]
        ):
            if s_val == sc:
                if solver == "ODE23":
                    e23 = float(evals)
                else:
                    erk = float(evals)
        ode23_evals.append(e23)
        rk4_evals.append(erk)

    x = np.arange(len(scenarios))
    width = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    b1 = ax1.bar(x - width / 2, ode23_evals, width, label="Adaptive ODE23 (FSAL)", color="#1f77b4")
    b2 = ax1.bar(x + width / 2, rk4_evals, width, label="Fixed-Step RK4", color="#d62728", alpha=0.85)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["Twin-T Notch\n(1.06 kHz)", "Quarter-Car\n(0.99 Hz)", "Coupled Tanks\n(Slow)", "Pulse + Decay\n(2 ms -> 10 s)"],
        fontsize=8.5,
    )
    ax1.set_ylabel("RHS Evaluations (log scale)")
    ax1.set_title("Multi-Timescale Solver Efficiency: ODE23 vs. RK4")
    ax1.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    speedups = [rk / max(o23, 1.0) for o23, rk in zip(ode23_evals, rk4_evals)]
    bars_sp = ax2.bar(x, speedups, width=0.5, color="#2ca02c", alpha=0.85)
    ax2.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        ["Twin-T Notch", "Quarter-Car", "Coupled Tanks", "Pulse + Decay"],
        fontsize=8.5,
    )
    ax2.set_ylabel("RHS Evaluation Reduction Factor (RK4 / ODE23)")
    ax2.set_title("Adaptive Step-Size Advantage Across 5 Orders of Magnitude")
    for bar in bars_sp:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}x",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(fig_dir / "solver_multitimescale.png", dpi=300)
    plt.close(fig)


def plot_chirp_and_bode(csv_dir: Path, fig_dir: Path) -> None:
    notch = load_csv_columns(csv_dir / "chirp_notch.csv")
    qc_chirp = load_csv_columns(csv_dir / "chirp_quartercar_f1.csv")
    qc_bode = load_csv_columns(csv_dir / "bode_quartercar.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    f_n = to_float_array(notch["freq_hz"])
    ax1.plot(f_n, to_float_array(notch["bode_mag"]), label="Analytical Bode |H(jω)|", color="#111111", linewidth=2.0)
    ax1.plot(f_n, to_float_array(notch["chirp_mag"]), label="Chirp Envelope Ratio", color="#1f77b4", linestyle="--", linewidth=1.6)
    idx_min = int(np.argmin(to_float_array(notch["chirp_mag"])))
    ax1.scatter([f_n[idx_min]], [to_float_array(notch["chirp_mag"])[idx_min]], color="#d62728", zorder=5,
                label=f"Detected Notch: {f_n[idx_min]:.1f} Hz")
    ax1.axvline(1061.03, color="#2ca02c", linestyle=":", linewidth=1.2, label="Nominal f₀ = 1061.0 Hz")
    ax1.set_xlabel("Frequency [Hz]")
    ax1.set_ylabel("Linear Gain Magnitude |H(f)|")
    ax1.set_title("Active Twin-T Notch (E12 R₃ = 6.8 kΩ, A = 1.5)")
    ax1.legend(loc="lower right")

    f_b = to_float_array(qc_bode["freq_hz"])
    db_b = to_float_array(qc_bode["bode_db"])
    f_c = to_float_array(qc_chirp["freq_hz"])
    db_c = to_float_array(qc_chirp["chirp_db"])
    ax2.semilogx(f_b, db_b, label="Analytical 4th-Order Bode [dB]", color="#111111", linewidth=2.0)
    ax2.semilogx(f_c, db_c, label="Slow Chirp Sweep (0.75–1.25 Hz)", color="#ff7f0e", linewidth=1.8)
    ax2.axvline(0.99, color="#d62728", linestyle=":", linewidth=1.2, label="f₁ = 0.99 Hz (35.1 dB)")
    ax2.axvline(6.28, color="#2ca02c", linestyle=":", linewidth=1.2, label="f₂ = 6.28 Hz (0.14x / -17.1 dB)")
    ax2.set_xlabel("Frequency [Hz] (log scale)")
    ax2.set_ylabel("Magnitude [dB]")
    ax2.set_title("Quarter-Car 4th-Order RLC / 2-DOF Suspension Bode & Chirp")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "chirp_notch_and_quartercar.png", dpi=300)
    plt.close(fig)


def plot_dc_motor_rls(csv_dir: Path, fig_dir: Path) -> None:
    cols = load_csv_columns(csv_dir / "dc_motor_rls.csv")
    t = to_float_array(cols["t_s"])

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), sharex=True)

    axes[0, 0].plot(t, to_float_array(cols["i_a_noisy_a"]), color="#aec7e8", linewidth=0.7, label="Measured i_a (noisy)")
    axes[0, 0].plot(t, to_float_array(cols["i_a_clean_a"]), color="#1f77b4", linewidth=1.6, label="Clean i_a [A]")
    axes[0, 0].set_ylabel("Armature Current i_a [A]")
    axes[0, 0].set_title("DC Motor Armature Current Response")
    axes[0, 0].legend(loc="upper left")

    axes[0, 1].plot(t, to_float_array(cols["omega_noisy_rad_s"]), color="#ffbb78", linewidth=0.7, label="Measured ω (noisy)")
    axes[0, 1].plot(t, to_float_array(cols["omega_clean_rad_s"]), color="#ff7f0e", linewidth=1.6, label="Clean ω [rad/s]")
    axes[0, 1].set_ylabel("Angular Velocity ω [rad/s]")
    axes[0, 1].set_title("DC Motor Rotor Speed Response")
    axes[0, 1].legend(loc="lower right")

    axes[1, 0].plot(t, to_float_array(cols["t_ld_true_nm"]), color="#111111", linestyle="--", linewidth=1.8, label="True T_ld [N·m]")
    axes[1, 0].plot(t, to_float_array(cols["t_ld_est_nm"]), color="#2ca02c", linewidth=1.6, label="Online RLS Estimate")
    axes[1, 0].axvline(0.2, color="#7f7f7f", linestyle=":", linewidth=1.0)
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Load Torque T_ld [N·m]")
    axes[1, 0].set_title("Online RLS Load Torque Tracking (Step at t₁ = 0.2 s)")
    axes[1, 0].legend(loc="lower right")

    axes[1, 1].plot(t, to_float_array(cols["r_a_true_ohm"]), color="#111111", linestyle="--", linewidth=1.8, label="True R_a [Ω]")
    axes[1, 1].plot(t, to_float_array(cols["r_a_est_ohm"]), color="#d62728", linewidth=1.6, label="Online RLS Estimate")
    axes[1, 1].axvline(0.4, color="#7f7f7f", linestyle=":", linewidth=1.0)
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Armature Resistance R_a [Ω]")
    axes[1, 1].set_title("Online RLS Resistance Drift Tracking (Step at t₂ = 0.4 s)")
    axes[1, 1].set_ylim(0.7, 1.8)
    axes[1, 1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(fig_dir / "dc_motor_mimo_rls.png", dpi=300)
    plt.close(fig)


def plot_coupled_tanks(csv_dir: Path, fig_dir: Path) -> None:
    traj = load_csv_columns(csv_dir / "coupled_tanks_trajectories.csv")
    reg = load_csv_columns(csv_dir / "coupled_tanks_regression.csv")

    t = to_float_array(traj["t_h"])
    q1 = to_float_array(reg["q1_m3h"])
    h1_true = to_float_array(reg["h1_true_m"])
    h1_pred = to_float_array(reg["h1_pred_m"])
    q2 = to_float_array(reg["q2_m3h"])
    h2_true = to_float_array(reg["h2_true_m"])
    h2_pred = to_float_array(reg["h2_pred_m"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))

    ax1.plot(t, to_float_array(traj["h1_lin_m"]), color="#1f77b4", linewidth=1.8, label="h₁ Linearized [m]")
    ax1.plot(t, to_float_array(traj["h2_lin_m"]), color="#ff7f0e", linewidth=1.8, label="h₂ Linearized [m]")
    ax1.plot(t, to_float_array(traj["h1_nl_m"]), color="#1f77b4", linestyle="--", linewidth=1.5, label="h₁ Torricelli [m]")
    ax1.plot(t, to_float_array(traj["h2_nl_m"]), color="#ff7f0e", linestyle="--", linewidth=1.5, label="h₂ Torricelli [m]")
    ax1.set_xlabel("Time [h]")
    ax1.set_ylabel("Tank Level [m]")
    ax1.set_title("Coupled Tanks: Linearized vs. Torricelli")
    ax1.legend(loc="lower right")

    ax2.plot(q1, h1_true, color="#1f77b4", linewidth=2.2, label="Simulated h₁(q₁)")
    ax2.plot(q1, h1_pred, color="#d62728", linestyle="--", linewidth=1.6, label="QR Deg-3 Fit")
    ax2.plot(q2, h2_true, color="#2ca02c", linewidth=2.2, label="Simulated h₂(q₂)")
    ax2.plot(q2, h2_pred, color="#111111", linestyle=":", linewidth=1.6, label="QR Deg-1 Fit (R²=1.0)")
    ax2.set_xlabel("Flow Rate q [m³/h]")
    ax2.set_ylabel("Tank Level h [m]")
    ax2.set_title("Batch Polynomial SysID (QR Decomposition)")
    ax2.legend(loc="upper left")

    ax3.plot(q1, (h1_true - h1_pred) * 1e3, color="#d62728", linewidth=1.6, label="h₁ Residual [mm]")
    ax3.plot(q2, (h2_true - h2_pred) * 1e3, color="#2ca02c", linewidth=1.6, label="h₂ Residual [mm]")
    ax3.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    ax3.set_xlabel("Flow Rate q [m³/h]")
    ax3.set_ylabel("Regression Residual [mm]")
    ax3.set_title("Identification Residuals")
    ax3.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "coupled_tanks_sysid.png", dpi=300)
    plt.close(fig)


def resolve_csv_dir(explicit_dir: str | None) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    if explicit_dir:
        return Path(explicit_dir)
    for candidate in (repo_root / "results", repo_root / "build" / "benchmark_test_out"):
        if (candidate / "multitimescale_benchmark.csv").is_file():
            return candidate
    raise FileNotFoundError(
        "No benchmark CSV directory found. Run `twin_benchmark` first or pass --csv-dir."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI portfolio figures from twin_benchmark CSVs.")
    parser.add_argument("--csv-dir", type=str, default=None, help="Directory containing CSV outputs from twin_benchmark.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for PNG figures (default: docs/figures).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    csv_dir = resolve_csv_dir(args.csv_dir)
    fig_dir = Path(args.out_dir) if args.out_dir else (repo_root / "docs" / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    configure_style()
    plot_multitimescale(csv_dir, fig_dir)
    plot_chirp_and_bode(csv_dir, fig_dir)
    plot_dc_motor_rls(csv_dir, fig_dir)
    plot_coupled_tanks(csv_dir, fig_dir)
    print(f"Generated 4 figures (300 DPI) in {fig_dir} from {csv_dir}.")


if __name__ == "__main__":
    main()
