"""Build report.md, report.tex and report.pdf from measured results.

Run from the submission root after training, sampling and plotting:

    python report/build_report.py
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
METRIC_DIR = ROOT / "outputs" / "metrics"


def load_json(name: str) -> dict:
    return json.loads((METRIC_DIR / name).read_text())


def fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def data_table() -> str:
    stats = json.loads((ROOT / "data/processed/data_stats.json").read_text())
    table = pd.read_csv(ROOT / "data/processed/pieces.csv")
    windows = load_json("windows_gru_s64.json")
    lines = [
        "| Split | Official pieces | Pieces used | Notes used | Windows (T=64) |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, label in [("train", "Train"), ("validation", "Validation"), ("test", "Test")]:
        pieces = windows[split]["pieces"]
        notes = windows[split]["notes"]
        lines.append(
            f"| {label} | {stats['per_split'][split]['pieces']} | {pieces} | "
            f"{notes:,} | {windows[split]['windows']:,} |"
        )
    return "\n".join(lines)


def results_table() -> str:
    first = load_json("test_gru_s64.json")
    uni = first["baselines_test"]["unigram"]
    bi = first["baselines_test"]["bigram"]
    numbers = json.loads((METRIC_DIR / "report_numbers.json").read_text())
    rows = [
        ("Unigram baseline", uni["cross_entropy"], uni["perplexity"], uni["top1_acc"], uni["top5_acc"], uni["top10_acc"]),
        ("Bigram baseline", bi["cross_entropy"], bi["perplexity"], bi["top1_acc"], bi["top5_acc"], bi["top10_acc"]),
    ]
    for m in numbers["models"]:
        rows.append(
            (
                m["model"],
                m["ce"],
                m["ppl"],
                m["top1"],
                m["top5"],
                m["top10"],
            )
        )
    best_ce = min(r[1] for r in rows)
    best_top1 = max(r[3] for r in rows)
    lines = [
        "| Model | Cross-entropy | Perplexity | Top-1 | Top-5 | Top-10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, ce, ppl, t1, t5, t10 in rows:
        ce_s = f"**{ce:.3f}**" if ce == best_ce else f"{ce:.3f}"
        t1_s = f"**{pct(t1)}**" if t1 == best_top1 else pct(t1)
        lines.append(
            f"| {name} | {ce_s} | {ppl:.2f} | {t1_s} | {pct(t5)} | {pct(t10)} |"
        )
    return "\n".join(lines)


def sampling_table() -> str:
    df = pd.read_csv(METRIC_DIR / "sampling_metrics.csv")
    df["label"] = np.where(
        df.temperature <= 0, "Greedy", df.temperature.map(lambda t: f"T = {t:.1f}")
    )
    order = ["Greedy"] + [f"T = {t:.1f}" for t in sorted(df.loc[df.temperature > 0, "temperature"].unique())]
    agg = df.groupby("label").mean(numeric_only=True).reindex(order)
    lines = [
        "| Decoding | Unique pitches (of 160) | Entropy (bits) | Repeat rate | 4-gram repetition | NLL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in agg.iterrows():
        lines.append(
            f"| {label} | {row['n_unique_pitches']:.1f} | {row['pitch_entropy_bits']:.2f} | "
            f"{row['repeat_rate']:.3f} | {row['repeated_4gram_ratio']:.3f} | "
            f"{row['continuation_nll']:.2f} |"
        )
    return "\n".join(lines)


def fill_numbers(text: str) -> str:
    first = load_json("test_gru_s64.json")
    main = first["test"]
    bigram = first["baselines_test"]["bigram"]
    numbers = json.loads((METRIC_DIR / "report_numbers.json").read_text())
    train_hist = pd.read_csv(METRIC_DIR / "train_gru_s64.csv")
    best_epoch = first["best_epoch"]
    best_row = train_hist[train_hist.epoch == best_epoch].iloc[0]

    by_run = {m["run"]: m for m in numbers["models"]}
    seq = {
        key: by_run[key]["ce"]
        for key in ("gru_s32", "gru_s64", "gru_s128")
        if key in by_run
    }

    preds = np.load(METRIC_DIR / "preds_gru_s64.npz", allow_pickle=True)
    err = np.abs(preds["pred_top1"].astype(int) - preds["y_true"].astype(int))
    error_sentence = (
        f"When the exact pitch is wrong, the average absolute error is "
        f"{err[err > 0].mean():.2f} semitones; {100 * (err <= 2).mean():.1f} % of "
        f"all predictions are within two semitones."
    )

    replacements = {
        "{{DATA_TABLE}}": data_table(),
        "{{RESULTS_TABLE}}": results_table(),
        "{{SAMPLING_TABLE}}": sampling_table(),
        "{{BIGRAM_CE}}": fmt(bigram["cross_entropy"], 2),
        "{{MAIN_CE}}": fmt(main["cross_entropy"], 2),
        "{{CE_GAIN}}": fmt(100 * (bigram["cross_entropy"] - main["cross_entropy"]) / bigram["cross_entropy"], 1),
        "{{BIGRAM_TOP1}}": pct(bigram["top1_acc"]),
        "{{MAIN_TOP1}}": pct(main["top1_acc"]),
        "{{BIGRAM_TOP5}}": pct(bigram["top5_acc"]),
        "{{MAIN_TOP5}}": pct(main["top5_acc"]),
        "{{SEQ32_CE}}": fmt(seq.get("gru_s32", float("nan")), 2),
        "{{SEQ64_CE}}": fmt(seq.get("gru_s64", float("nan")), 2),
        "{{SEQ128_CE}}": fmt(seq.get("gru_s128", float("nan")), 2),
        "{{TRAIN_LOSS}}": fmt(best_row["train_loss"], 2),
        "{{VAL_LOSS}}": fmt(best_row["val_loss"], 2),
        "{{ERROR_SENTENCE}}": error_sentence,
    }
    for key, value in replacements.items():
        text = text.replace(key, value)
    return text


def main() -> None:
    template = (REPORT_DIR / "report_template.md").read_text()
    text = fill_numbers(template)
    md_path = REPORT_DIR / "report.md"
    md_path.write_text(text)
    print(f"wrote {md_path}")

    os.chdir(REPORT_DIR)
    import pypandoc

    common = [
        "--resource-path=..",
        "--pdf-engine=xelatex",
        "-V",
        "geometry:margin=1.9cm",
        "-V",
        "fontsize=10pt",
        "-V",
        "linestretch=1.0",
        "-V",
        "colorlinks=true",
        "-V",
        "linkcolor=blue",
        "-V",
        "urlcolor=blue",
    ]
    pypandoc.convert_file(
        "report.md", "pdf", outputfile="../report.pdf", extra_args=common
    )
    pypandoc.convert_file(
        "report.md",
        "latex",
        outputfile="report.tex",
        extra_args=[
            "--resource-path=..",
            "--standalone",
            "-V",
            "geometry:margin=1.9cm",
            "-V",
            "fontsize=10pt",
            "-V",
            "linestretch=1.0",
        ],
    )
    print("wrote ../report.pdf and report.tex")
    try:
        out = subprocess.run(
            ["pdfinfo", "../report.pdf"], capture_output=True, text=True, check=False
        ).stdout
        for line in out.splitlines():
            if line.startswith("Pages:"):
                print(line)
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
