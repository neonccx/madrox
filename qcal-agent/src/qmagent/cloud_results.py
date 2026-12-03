"""Export measured IQ responses and experiment-specific, local result figures.

Amplitude means abs(mean(I + 1j*Q)), NOT mean(abs(I + 1j*Q)). Values remain
in receiver units: neither normalized network-analyzer S21 nor calibrated dBm.
All ADC windows are exported; the overview figure explicitly uses window 0.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def summarize_iq(records: list[dict], arrays: list[np.ndarray]) -> list[dict]:
    """Keep scan coordinates and one response row per point and ADC window."""
    if not records or len(records) != len(arrays):
        raise ValueError("每个扫描点必须对应一份非空IQ数据")
    rows = []
    for record, values in zip(records, arrays):
        iq = np.asarray(values, dtype=float)
        if (iq.ndim != 3 or iq.shape[0] < 1 or iq.shape[1] < 1
                or iq.shape[2] != 2 or not np.isfinite(iq).all()):
            raise ValueError("IQ必须为有限数值数组[shots, windows, 2]")
        for window in range(iq.shape[1]):
            mean_i, mean_q = iq[:, window, :].mean(axis=0)
            rows.append({"index": record["index"], "role": record["role"],
                         "coordinates_json": json.dumps(record["coordinates"], sort_keys=True),
                         "window": window, "shots": len(iq),
                         "mean_i": float(mean_i), "mean_q": float(mean_q),
                         "amplitude": float(np.hypot(mean_i, mean_q)),
                         "phase_rad": float(np.arctan2(mean_q, mean_i))})
    return rows


def write_cloud_results(directory: Path, tool: str, records: list[dict],
                        arrays: list[np.ndarray]) -> None:
    """Write a reusable CSV and measured-data figure without touching the QPU."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = summarize_iq(records, arrays)
    with (directory / "response.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    analysis_path = directory / "analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding='utf-8')) if analysis_path.exists() else {}
    signals = [row for row in rows if row["role"] == "signal" and row["window"] == 0]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    try:
        if tool == "sq.iqraw":
            for record, iq in zip(records, arrays):
                axes[0].scatter(iq[:, 0, 0], iq[:, 0, 1], s=4, alpha=.35, label=record["role"])
                axes[1].hist(iq[:, 0, 0], bins=40, alpha=.45, label=record["role"])
            axes[0].set(xlabel="I (receiver units)", ylabel="Q (receiver units)", title="Nominal 0/1 IQ clouds")
            axes[0].set_aspect("equal", adjustable="datalim")
            axes[1].set(xlabel="I (receiver units)", ylabel="Shot count", title="I marginal (not classifier fidelity)")
        elif tool == 'sq.s21_df':
            from .readout_refinement import analyze_readout_refinement
            curve = analyze_readout_refinement(records, arrays)['discrimination_curve']
            x = [row['frequency_hz'] / 1e9 for row in curve]
            axes[0].plot(x, [row['normalized_distance'] for row in curve], '.-')
            axes[0].set(xlabel='Readout frequency (GHz)', ylabel='Center distance / pooled RMS noise')
            axes[1].errorbar(x, [row['heldout_accuracy'] for row in curve],
                             yerr=[row['accuracy_standard_error'] for row in curve], fmt='o-')
            axes[1].set(xlabel='Readout frequency (GHz)', ylabel='Held-out nominal assignment accuracy',
                        title='Selection scan, NOT independent final validation')
        elif tool in {"sq.s21_power2d", "sq.s21_zpa2d"}:
            row_key = "readout_amplitude" if tool == "sq.s21_power2d" else "z_bias"
            coordinates = [json.loads(row["coordinates_json"]) for row in signals]
            frequencies = sorted({c["frequency_hz"] for c in coordinates})
            biases = sorted({c[row_key] for c in coordinates})
            for ax, field, title in zip(axes, ("amplitude", "phase_rad"), ("Amplitude (receiver units)", "Wrapped phase (rad)")):
                grid = np.full((len(biases), len(frequencies)), np.nan)
                for coordinate, response in zip(coordinates, signals):
                    grid[biases.index(coordinate[row_key]), frequencies.index(coordinate["frequency_hz"])] = response[field]
                mesh = ax.pcolormesh(np.array(frequencies) / 1e9, biases,
                                     np.ma.masked_invalid(grid), shading="nearest",
                                     cmap="twilight" if field == "phase_rad" else "viridis")
                figure.colorbar(mesh, ax=ax)
                ax.set(xlabel="Readout frequency (GHz)", ylabel=row_key + " (SDK units)", title=title)
        else:
            coordinates = [json.loads(row["coordinates_json"]) for row in signals]
            key = ("frequency_hz" if tool in {"sq.s21", "sq.spectroscopy"}
                   else "amplitude" if tool == "sq.piamp"
                   else "depth" if tool == "sq.xeb" else "delay_us")
            scale = 1e9 if key == "frequency_hz" else 1
            x = np.array([c[key] for c in coordinates]) / scale
            if tool == "sq.s21":
                order = np.argsort(x)
                axes[0].plot(x[order], np.array([r["amplitude"] for r in signals])[order], ".-")
                axes[1].plot(x[order], np.array([r["phase_rad"] for r in signals])[order], ".-")
                axes[0].set(ylabel="Amplitude (receiver units)")
                axes[1].set(ylabel="Wrapped phase (rad)")
            else:
                # Raw response remains visible even if reference classification or
                # fitting failed; never replace a failed result with a fitted curve.
                for field in ("mean_i", "mean_q"):
                    axes[0].scatter(x, [row[field] for row in signals], s=12, label=field)
                curve = analysis.get("curve", {})
                quadratures = analysis.get("quadratures", {})
                if "nominal_excited_probability" in curve:
                    axes[1].plot(curve[key], curve["nominal_excited_probability"], ".-")
                    axes[1].set(ylabel="Nominal excited probability")
                elif quadratures:
                    for component in ("i", "q"):
                        axes[1].plot(quadratures["delay_us"], quadratures[component], ".-", label=component)
                    axes[1].set(ylabel="Ramsey coherence quadrature")
                elif tool == "sq.xeb" and "measurement" in curve:
                    axes[1].errorbar(curve["sweep"]["values"], curve["measurement"]["i"],
                                     yerr=curve["measurement"]["q"], fmt="o-")
                    axes[1].set(ylabel="XEB correlation (includes SPAM)")
                elif tool == "sq.spectroscopy" and "measurement" in curve:
                    axes[1].plot(np.array(curve["sweep"]["values"]) / 1e9, curve["measurement"]["i"], ".-")
                    axes[1].set(ylabel="Nominal excited probability")
                else:
                    axes[1].scatter(x, [row["amplitude"] for row in signals], s=12)
                    axes[1].set(ylabel="Amplitude (receiver units)", title="Population unavailable; raw response only")
                axes[0].set(ylabel="Mean I / Q (receiver units)")
            label = "Frequency (GHz)" if key == "frequency_hz" else key
            for ax in axes:
                ax.set_xlabel(label)
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
            ax.grid(alpha=.15)
        figure.suptitle(f"{tool} | measured data | ADC window 0 | requires review")
        figure.savefig(directory / "plot.png", dpi=160)
    finally:
        plt.close(figure)
