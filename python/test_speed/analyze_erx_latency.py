"""Summarize ERX stage traces and plot latency composition by scan shape."""

import argparse
import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TRACE_NAME = re.compile(r"erx_stages_(\d+)pixels_(\d+)lines_(\d+)bands\.csv")
STAGE_LABELS = {
    "projection_ns": "Projection",
    "projection_validation_ns": "Projection input validation / conversion",
    "projection_matmul_ns": "Projection matrix product",
    "line_mean_ns": "Line mean",
    "line_covariance_ns": "Line covariance",
    "background_update_ns": "Background update",
    "center_ns": "Centering",
    "cholesky_ns": "Cholesky",
    "solve_ns": "Linear solve",
    "distance_norm_ns": "Distance norm",
    "normalization_ns": "Score normalization",
    "unattributed_ns": "Unattributed",
}


def summarize_trace(path, shape, phase):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        stages = [key for key in STAGE_LABELS if key in (reader.fieldnames or ())]
        if not stages:
            raise ValueError(f"No stage columns in {path.name}")
        rows = [row for row in reader if row["has_score"] == ("1" if phase == "scored" else "0")]
    if not rows:
        return None, []
    forward = np.array([int(row["forward_ns"]) for row in rows], dtype=np.int64)
    total = forward.sum()
    if total <= 0:
        raise ValueError(f"No positive forward time in {path.name}")

    samples = {
        stage: [None if row[stage] in ("", "not_executed") else int(row[stage])
                for row in rows]
        for stage in stages
    }
    measured = sum(sum(value for value in values if value is not None)
                   for stage, values in samples.items() if stage != "unattributed_ns")
    residual = total - measured
    if residual < 0:
        raise ValueError(f"Stage times exceed forward time in {path.name}")
    if "unattributed_ns" in samples:
        if sum(samples["unattributed_ns"]) != residual:
            raise ValueError(f"Unattributed timing does not reconcile in {path.name}")

    pixels, lines, bands = shape
    group = {"n_pixels": pixels, "n_lines": lines, "n_bands": bands, "phase": phase}
    summary = []
    for stage in STAGE_LABELS:
        if stage != "unattributed_ns" and stage not in samples:
            continue
        if stage == "unattributed_ns":
            count = len(rows)
            stage_total = residual
        else:
            values = [value for value in samples[stage] if value is not None]
            count = len(values)
            stage_total = sum(values)
        summary.append({
            **group, "stage": stage, "sample_count": len(rows), "executed_count": count,
            "mean_us_when_executed": round(stage_total / count / 1000, 6) if count else "not_executed",
            "share_pct": round(100 * stage_total / total, 6),
        })
    return np.percentile(forward, [50, 95, 99]) / 1000, summary


def analyze(run_dir, phase):
    traces = {}
    for path in run_dir.glob("erx_stages_*.csv"):
        match = TRACE_NAME.fullmatch(path.name)
        if match:
            traces[tuple(map(int, match.groups()))] = path
    if not traces:
        raise ValueError(f"No ERX stage traces in {run_dir}")

    shapes, percentiles, rows = [], [], []
    shares = {stage: [] for stage in STAGE_LABELS}
    for shape, path in sorted(traces.items()):
        latency, summary = summarize_trace(path, shape, phase)
        if latency is None:
            continue
        shapes.append(shape)
        percentiles.append(latency)
        rows.extend(summary)
        by_stage = {row["stage"]: row["share_pct"] for row in summary}
        for stage in shares:
            shares[stage].append(by_stage.get(stage, 0))
    if not rows:
        raise ValueError(f"No {phase} rows in {run_dir}")

    csv_path = run_dir / f"erx_latency_{phase}_summary.csv"
    fields = list(rows[0])
    if phase == "scored":
        fields = ["n_bands", "stage", "mean_us_when_executed", "share_pct"]
        if len({pixels for pixels, _, _ in shapes}) > 1:
            fields.insert(0, "n_pixels")
        if len({lines for _, lines, _ in shapes}) > 1:
            fields.insert(0, "n_lines")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    x = np.arange(len(shapes))
    labels = [str(bands) for _, _, bands in shapes]
    xlabel = "Input spectral bands"
    if len({shape[:2] for shape in shapes}) > 1:
        labels = [f"{pixels}×{lines}×{bands}" for pixels, lines, bands in shapes]
        xlabel = "Scan shape (pixels × lines × bands)"

    fig, (share_ax, latency_ax) = plt.subplots(
        2, 1, figsize=(max(10, 0.5 * len(shapes) + 4), 7),
        sharex=True, layout="constrained",
    )
    bottom = np.zeros(len(shapes))
    for i, (stage, values) in enumerate(shares.items()):
        if any(values):
            color = "#9ca3af" if stage == "unattributed_ns" else plt.cm.tab20(2 * i % 19)
            share_ax.bar(x, values, bottom=bottom, label=STAGE_LABELS[stage], color=color)
            bottom += values
    share_ax.set(title=f"ERX latency composition ({phase} lines)", ylabel="Share of forward (%)", ylim=(0, 100))
    share_ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    for label, values in zip(("P50", "P95", "P99"), np.array(percentiles).T):
        latency_ax.plot(x, values, marker="o", markersize=3, label=label)
    latency_ax.set(xlabel=xlabel, ylabel="Forward latency (µs)")
    latency_ax.set_xticks(x, labels, rotation=35 if "×" in labels[0] else 0)
    latency_ax.grid(axis="y", alpha=0.25)
    latency_ax.legend(frameon=False)
    plot_path = run_dir / f"erx_latency_{phase}.png"
    fig.savefig(plot_path, dpi=170)
    plt.close(fig)
    return csv_path, plot_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Benchmark directory containing ERX stage CSVs.")
    parser.add_argument("--phase", choices=("scored", "warmup"), default="scored")
    args = parser.parse_args()
    try:
        outputs = analyze(args.run_dir, args.phase)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
