"""End-to-end reproduction entry point.

    python -m musicgen.run_all              # full pipeline
    python -m musicgen.run_all --quick      # tiny smoke test (~1 min)

Steps: download (optional) -> parse corpus -> train 5 configurations ->
sample continuations -> figures -> summary tables.
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import config, data, plots, sampling, specs
from . import train as train_mod


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--quick", action="store_true", help="tiny smoke configuration")
    parser.add_argument("--runs", nargs="+", default=list(specs.RUNS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--notes", type=int, default=160)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    t0 = time.time()
    if not args.skip_download and not config.META_CSV.exists():
        from .download import download

        download()

    table = data.prepare_corpus()
    tokens = data.load_piece_tokens(table)

    if args.quick:
        n_train, n_val, n_test, stride, epochs = 8, 4, 6, 64, 2
    else:
        n_train, n_val, n_test, stride, epochs = 120, 30, 40, 24, 10
    if args.epochs is not None:
        epochs = args.epochs

    results = []
    for run_name in args.runs:
        cfg = dict(specs.RUNS[run_name])
        cfg.update(
            name=run_name,
            num_threads=args.threads,
            epochs=epochs,
            n_train_pieces=n_train,
            n_val_pieces=n_val,
            n_test_pieces=n_test,
            stride=stride,
        )
        results.append(train_mod.train_run(cfg, table, tokens))

    (config.METRIC_DIR / "summary.csv").write_text(
        pd.DataFrame(
            [
                {
                    "run": r["run"],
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
                for r in results
            ]
        ).to_csv(index=False)
    )

    main_run = "gru_s64" if "gru_s64" in args.runs else args.runs[0]
    sampling.run_sampling_study(
        run_name=main_run, n_seeds=args.seeds, n_new=args.notes
    )
    from .report_tables import build_tables

    build_tables()
    plots.plot_all()

    with open(config.METRIC_DIR / "run_all.json", "w") as fh:
        json.dump(
            {
                "runs": list(args.runs),
                "main_run": main_run,
                "quick": args.quick,
                "seconds": round(time.time() - t0, 1),
            },
            fh,
            indent=2,
        )
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
