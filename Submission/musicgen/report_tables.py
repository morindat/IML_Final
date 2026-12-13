"""Build Markdown tables and a numbers file for the report."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, specs

RUN_LABEL = {
    "gru_s32": "GRU (T=32)",
    "gru_s64": "GRU (T=64)",
    "gru_s128": "GRU (T=128)",
    "lstm_s64": "LSTM (T=64)",
    "mlp_s64": "MLP (T=64)",
}


def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def refresh_summary() -> None:
    """Rebuild summary.csv from the per-run test JSON files."""
    rows = []
    for run in specs.RUNS:
        path = config.METRIC_DIR / f"test_{run}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        rows.append(
            {
                "run": run,
                "model_type": r["model_type"],
                "seq_len": r["seq_len"],
                "parameters": r["n_parameters"],
                "test_ce": r["test"]["cross_entropy"],
                "test_ppl": r["test"]["perplexity"],
                "top1": r["test"]["top1_acc"],
                "top5": r["test"]["top5_acc"],
                "top10": r["test"]["top10_acc"],
                "bigram_ce": r["baselines_test"]["bigram"]["cross_entropy"],
                "bigram_top1": r["baselines_test"]["bigram"]["top1_acc"],
            }
        )
    if rows:
        pd.DataFrame(rows).sort_values("run").to_csv(
            config.METRIC_DIR / "summary.csv", index=False
        )


def build_tables() -> dict:
    refresh_summary()
    rows = []
    results = {}
    for run in specs.RUNS:
        p = config.METRIC_DIR / f"test_{run}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        results[run] = r
        base = r["baselines_test"]["bigram"]
        rows.append(
            {
                "run": run,
                "model": RUN_LABEL[run],
                "T": r["seq_len"],
                "params": r["n_parameters"],
                "ce": r["test"]["cross_entropy"],
                "ppl": r["test"]["perplexity"],
                "top1": r["test"]["top1_acc"],
                "top5": r["test"]["top5_acc"],
                "top10": r["test"]["top10_acc"],
                "bigram_ce": base["cross_entropy"],
                "ce_gain": 100 * (base["cross_entropy"] - r["test"]["cross_entropy"]) / base["cross_entropy"],
            }
        )
    model_table = pd.DataFrame(rows)

    baseline_table = None
    if results:
        first = next(iter(results.values()))["baselines_test"]
        baseline_table = pd.DataFrame(
            [
                {
                    "model": "Unigram frequency",
                    "ce": first["unigram"]["cross_entropy"],
                    "ppl": first["unigram"]["perplexity"],
                    "top1": first["unigram"]["top1_acc"],
                    "top5": first["unigram"]["top5_acc"],
                    "top10": first["unigram"]["top10_acc"],
                },
                {
                    "model": "Bigram frequency",
                    "ce": first["bigram"]["cross_entropy"],
                    "ppl": first["bigram"]["perplexity"],
                    "top1": first["bigram"]["top1_acc"],
                    "top5": first["bigram"]["top5_acc"],
                    "top10": first["bigram"]["top10_acc"],
                },
            ]
        )

    table_md = []
    if not model_table.empty:
        table_md.append("### Next-note prediction on the held-out test split\n")
        table_md.append(
            "| Model | T | Params | CE (nats) | PPL | Top-1 | Top-5 | Top-10 | CE gain vs bigram |"
        )
        table_md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in model_table.iterrows():
            table_md.append(
                f"| {r['model']} | {r['T']} | {r['params']:,} | {r['ce']:.3f} | "
                f"{r['ppl']:.2f} | {r['top1']:.3f} | {r['top5']:.3f} | "
                f"{r['top10']:.3f} | {r['ce_gain']:.1f}% |"
            )
        if baseline_table is not None:
            for _, r in baseline_table.iterrows():
                table_md.append(
                    f"| {r['model']} | - | - | {r['ce']:.3f} | {r['ppl']:.2f} | "
                    f"{r['top1']:.3f} | {r['top5']:.3f} | {r['top10']:.3f} | - |"
                )
        table_md.append("")

    # Sampling table
    sampling_path = config.METRIC_DIR / "sampling_metrics.csv"
    sampling_table = None
    if sampling_path.exists():
        s = pd.read_csv(sampling_path)
        s["strategy"] = np.where(
            s.temperature <= 0, "greedy", s.temperature.map(lambda t: f"T={t:.1f}")
        )
        agg = (
            s.groupby("strategy")
            .agg(
                n=("midi_file", "size"),
                unique=("unique_ratio", "mean"),
                entropy=("pitch_entropy_bits", "mean"),
                repeat=("repeat_rate", "mean"),
                rep4=("repeated_4gram_ratio", "mean"),
                js=("js_vs_train", "mean"),
                nll=("continuation_nll", "mean"),
            )
            .reset_index()
        )
        order = ["greedy"] + [x for x in agg.strategy if x.startswith("T=")]
        agg["ord"] = agg.strategy.map({v: i for i, v in enumerate(order)})
        agg = agg.sort_values("ord").drop(columns="ord")
        sampling_table = agg
        table_md.append("### Sampling strategy (3 held-out seeds, 160 generated notes each)\n")
        table_md.append(
            "| Strategy | Files | Unique pitch ratio | Pitch entropy (bits) | Repeat rate | Repeated 4-grams | JS vs train | Model NLL |"
        )
        table_md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in agg.iterrows():
            table_md.append(
                f"| {r['strategy']} | {int(r['n'])} | {r['unique']:.3f} | "
                f"{r['entropy']:.2f} | {r['repeat']:.3f} | {r['rep4']:.3f} | "
                f"{r['js']:.3f} | {r['nll']:.3f} |"
            )
        table_md.append("")

    # Window table
    window_rows = []
    for run in specs.RUNS:
        p = config.METRIC_DIR / f"windows_{run}.json"
        if p.exists():
            w = json.loads(p.read_text())
            window_rows.append(
                {
                    "run": run,
                    "T": w["seq_len"],
                    "train": w["train"]["windows"],
                    "val": w["validation"]["windows"],
                    "test": w["test"]["windows"],
                    "train_notes": w["train"]["notes"],
                }
            )
    window_table = pd.DataFrame(window_rows)
    if not window_table.empty:
        table_md.append("### Windows used (stride 24, piece-level splits)\n")
        table_md.append("| Run | T | Train windows | Val windows | Test windows | Train notes |")
        table_md.append("|---|---:|---:|---:|---:|---:|")
        for _, r in window_table.iterrows():
            table_md.append(
                f"| {r['run']} | {r['T']} | {r['train']:,} | {r['val']:,} | "
                f"{r['test']:,} | {r['train_notes']:,} |"
            )
        table_md.append("")

    (config.METRIC_DIR / "tables.md").write_text("\n".join(table_md))

    numbers = {}
    if not model_table.empty:
        best = model_table.sort_values("ce").iloc[0]
        numbers = {
            "best_run": best["run"],
            "best_ce": float(best["ce"]),
            "best_ppl": float(best["ppl"]),
            "best_top1": float(best["top1"]),
            "best_top5": float(best["top5"]),
            "bigram_ce": float(best["bigram_ce"]),
            "ce_gain_pct": float(best["ce_gain"]),
            "models": model_table.to_dict(orient="records"),
        }
        if "gru_s32" in results and "gru_s128" in results:
            numbers["seq32_ce"] = results["gru_s32"]["test"]["cross_entropy"]
            numbers["seq128_ce"] = results["gru_s128"]["test"]["cross_entropy"]
            numbers["seq32_top1"] = results["gru_s32"]["test"]["top1_acc"]
            numbers["seq128_top1"] = results["gru_s128"]["test"]["top1_acc"]
        if "lstm_s64" in results:
            numbers["lstm_top1"] = results["lstm_s64"]["test"]["top1_acc"]
            numbers["gru_top1"] = results["gru_s64"]["test"]["top1_acc"]
        if "mlp_s64" in results:
            numbers["mlp_ce"] = results["mlp_s64"]["test"]["cross_entropy"]
            numbers["gru_ce"] = results["gru_s64"]["test"]["cross_entropy"]
        if sampling_table is not None:
            numbers["sampling"] = sampling_table.to_dict(orient="records")
    (config.METRIC_DIR / "report_numbers.json").write_text(json.dumps(numbers, indent=2))
    return numbers


if __name__ == "__main__":
    print(json.dumps(build_tables(), indent=2)[:2000])
