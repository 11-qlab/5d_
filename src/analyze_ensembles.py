#!/usr/bin/env python3

import argparse
import csv
import glob
import json
import math
import os

import numpy as np


def integrated_autocorr_time(x, max_lag=None):
    """
    Sokal-style windowed integrated autocorrelation time:
      tau_int = 0.5 + sum_{t=1}^{W} rho(t)
    truncated self-consistently at W <= c * tau_int (c = 5).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 8:
        return 0.5, 1, float(n)

    centered = x - np.mean(x)
    var = float(np.dot(centered, centered) / n)
    if var <= 1e-18:
        return 0.5, 1, float(n)

    if max_lag is None:
        max_lag = min(n // 2, 200)

    # FFT autocorrelation
    fsize = 1 << int(math.ceil(math.log2(2 * n)))
    ft = np.fft.rfft(centered, n=fsize)
    acov = np.fft.irfft(ft * np.conj(ft), n=fsize)[:max_lag + 1] / n
    rho = acov / acov[0]

    tau = 0.5
    window = 1
    for t in range(1, max_lag + 1):
        tau += float(rho[t])
        window = t
        if t >= 5.0 * tau:
            break

    tau = max(0.5, tau)
    n_eff = max(1.0, n / (2.0 * tau))
    return float(tau), int(window), float(n_eff)


def load_observables(obs_path):
    cols = {}
    with open(obs_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def analyze_dir(results_root):
    summary_paths = sorted(glob.glob(os.path.join(results_root, "**", "summary.json"), recursive=True))
    rows = []

    for sp in summary_paths:
        run_dir = os.path.dirname(sp)
        rel_name = os.path.relpath(run_dir, results_root)
        with open(sp, "r") as f:
            s = json.load(f)

        obs_path = os.path.join(run_dir, "observables.csv")
        tau_mag, win_mag, neff_mag = 0.5, 1, float(s.get("samples", 0))
        tau_n5, win_n5, neff_n5 = 0.5, 1, float(s.get("samples", 0))
        std_mag = None
        std_phi2 = None

        if os.path.exists(obs_path):
            obs = load_observables(obs_path)
            if "magnetization" in obs and len(obs["magnetization"]) > 0:
                tau_mag, win_mag, neff_mag = integrated_autocorr_time(obs["magnetization"])
                std_mag = float(np.std(obs["magnetization"], ddof=1)) if len(obs["magnetization"]) > 1 else 0.0
            if "n5" in obs and len(obs["n5"]) > 0:
                tau_n5, win_n5, neff_n5 = integrated_autocorr_time(obs["n5"])
            if "phi2" in obs and len(obs["phi2"]) > 0:
                std_phi2 = float(np.std(obs["phi2"], ddof=1)) if len(obs["phi2"]) > 1 else 0.0

        sem_mag = (std_mag / math.sqrt(neff_mag)) if std_mag is not None and neff_mag > 0 else None
        sem_phi2 = (std_phi2 / math.sqrt(neff_mag)) if std_phi2 is not None and neff_mag > 0 else None

        row = {
            "run": rel_name,
            "m2": s.get("m2"),
            "lambda": s.get("lambda"),
            "xi": s.get("xi"),
            "kappa5": s.get("kappa5"),
            "gamma_vol": s.get("gamma_vol"),
            "samples": s.get("samples"),
            "n_eff_mag": round(neff_mag, 2),
            "tau_int_mag": round(tau_mag, 4),
            "tau_int_n5": round(tau_n5, 4),
            "mean_n5": s.get("mean_n5"),
            "std_n5": s.get("std_n5"),
            "mean_phi2": s.get("mean_phi2"),
            "sem_phi2": round(sem_phi2, 6) if sem_phi2 is not None else None,
            "abs_magnetization": s.get("abs_magnetization"),
            "sem_mag": round(sem_mag, 6) if sem_mag is not None else None,
            "binder_cumulant": s.get("binder_cumulant"),
            "susceptibility_proxy": s.get("susceptibility_proxy"),
            "mean_curv_phi2_cov": s.get("mean_curv_phi2_cov"),
            "mean_acc_25": s.get("mean_acc_25"),
            "mean_acc_52": s.get("mean_acc_52"),
        }
        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results", help="Root results directory to scan.")
    parser.add_argument("--out-json", default="results/ensemble_report.json")
    parser.add_argument("--out-csv", default="results/ensemble_report.csv")
    args = parser.parse_args()

    rows = analyze_dir(args.root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    with open(args.out_json, "w") as f:
        json.dump(rows, f, indent=2)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Analyzed {len(rows)} run(s).")
    print(f"JSON: {args.out_json}")
    print(f"CSV:  {args.out_csv}")


if __name__ == "__main__":
    main()
