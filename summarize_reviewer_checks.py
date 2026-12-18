"""Verifikasi metrik terhadap prediksi tersimpan, lalu ringkas hasil aktual reviewer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def masks(meta):
    transition = meta["transition"].to_numpy(dtype=bool)
    five = np.isclose(meta["gap_minutes"], 5)
    return {"all": np.ones(len(meta), dtype=bool), "exact_5_min": five,
            "other_horizons": ~five, "transition": transition, "stable": ~transition,
            "transition_exact_5_min": transition & five}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path,
                        help="Resolve archived inputs under this repository without editing the manifest.")
    args = parser.parse_args()
    output = args.output.resolve()
    status = json.loads((output / "RUN_STATUS.json").read_text())
    assert status["status"] == "completed", "Training incomplete; do not report final results."
    manifest = json.loads((output / "input_manifest.json").read_text())
    input_dir = (args.root.resolve() / "artifacts" if args.root is not None
                 else Path(manifest["config"]["input"]))
    schema = (args.root.resolve() / "backend" / "phase6_best_model" / "feature_columns.json"
              if args.root is not None else Path(manifest["config"]["schema"]))
    for name, expected in manifest["hashes"].items():
        path = schema if name == schema.name else input_dir / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    preds = pd.read_csv(output / "all_predictions.csv")
    metrics = pd.read_csv(output / "all_subgroup_metrics.csv")
    meta = pd.read_csv(output / "test_sequence_ids.csv")
    assert len(meta) == 267 and meta.episode_id.nunique() == 6
    assert sum(meta.transition) == 75 and sum(np.isclose(meta.gap_minutes, 5)) == 214
    assert not meta.duplicated(["episode_id", "target_time"]).any()
    assert np.array_equal(meta.transition, meta.observed_label != meta.target_label)
    groups = dict(tuple(preds.groupby(["model", "seed"], sort=False)))
    assert len(groups) == 41
    seeds = {42, 123, 7, 2024, 999}
    for name, group in preds.groupby("model"):
        assert set(group.seed) == ({-1} if name == "persistence" else seeds), name
    subset_masks = masks(meta)
    for (model, seed), group in groups.items():
        group = group.reset_index(drop=True)
        pd.testing.assert_frame_equal(group[meta.columns], meta)
        assert set(group.prediction).issubset({0, 1, 2})
        rows = metrics[(metrics.model == model) & (metrics.seed == seed)]
        assert len(rows) == len(subset_masks)
        for name, mask in subset_masks.items():
            row = rows[rows.subset == name].iloc[0]
            y, pred = meta.target_label.to_numpy()[mask], group.prediction.to_numpy()[mask]
            assert row["n"] == mask.sum()
            assert row["n_episodes"] == meta.loc[mask, "episode_id"].nunique()
            assert [row.low_support, row.medium_support, row.high_support] == [(y == c).sum() for c in range(3)]
            assert np.isclose(row.accuracy, accuracy_score(y, pred), atol=1e-14, rtol=0)
            assert np.isclose(row.macro_f1_fixed3,
                              f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
                              atol=1e-14, rtol=0)
    search = pd.read_csv(output / "neural_validation_search.csv")
    valpred = pd.read_csv(output / "validation_search_predictions.csv")
    valmeta = pd.read_csv(output / "validation_sequence_ids.csv")
    locked = json.loads((output / "locked_neural_selection.json").read_text())
    assert len(search) == 9 and len(valpred) == 9*114
    for (model, candidate), group in valpred.groupby(["model", "candidate"]):
        group = group.reset_index(drop=True)
        pd.testing.assert_frame_equal(group[valmeta.columns], valmeta)
        row = search[(search.model == model) & (search.candidate == candidate)].iloc[0]
        assert np.isclose(row.validation_macro_f1, f1_score(group.target_label, group.prediction,
                          labels=[0, 1, 2], average="macro", zero_division=0), atol=1e-14, rtol=0)
    for model, chosen in locked["chosen"].items():
        values = search[search.model == model].sort_values("candidate").validation_macro_f1.to_numpy()
        assert chosen == int(np.argmax(values))
    training = pd.read_csv(output / "neural_evaluation_training.csv")
    expected_fits = len(seeds) * sum(len({0, candidate}) for candidate in locked["chosen"].values())
    assert len(training) == expected_fits
    assert ((training.best_epoch >= 1) & (training.best_epoch <= training.epochs) & (training.epochs <= 100)).all()
    assert len(list(output.glob("*.keras"))) == expected_fits
    summary = metrics.groupby(["model", "subset"], sort=False).agg(
        runs=("seed", "size"), n=("n", "first"), episodes=("n_episodes", "first"),
        macro_f1_mean=("macro_f1_fixed3", "mean"), macro_f1_sd=("macro_f1_fixed3", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
    ).reset_index()
    summary.to_csv(output / "SUMMARY_MULTISEED.csv", index=False)
    full = metrics[(metrics.model == "RF_full") & (metrics.subset == "all")].set_index("seed")
    ablation = metrics[(metrics.model == "RF_without_bookkeeping") & (metrics.subset == "all")].set_index("seed")
    delta = ablation.macro_f1_fixed3 - full.macro_f1_fixed3
    paired = []
    for model in ("CNN", "CNN_LSTM", "CNN_BiLSTM"):
        default = metrics[(metrics.model == model+"_default_cpu") & (metrics.subset == "all")].set_index("seed")
        selected = metrics[(metrics.model == model+"_validation_selected") & (metrics.subset == "all")].set_index("seed")
        diff = selected.macro_f1_fixed3 - default.macro_f1_fixed3
        for seed in sorted(seeds):
            paired.append(dict(model=model, seed=seed, default_macro_f1=default.loc[seed, "macro_f1_fixed3"],
                               selected_macro_f1=selected.loc[seed, "macro_f1_fixed3"], delta=diff.loc[seed]))
    pd.DataFrame(paired).to_csv(output / "NEURAL_PAIRED_CPU_COMPARISON.csv", index=False)
    state = {
        "status": "PASS", "prediction_groups": len(groups), "test_predictions": len(preds),
        "subgroup_metric_rows_recomputed": len(metrics), "validation_candidates_recomputed": len(search),
        "validation_selection_matches_locked_choices": True, "selected": locked["chosen"],
        "rf_baseline_reproduction": json.loads((output / "rf_baseline_gate.json").read_text()),
        "bookkeeping_ablation": {"delta_mean": float(delta.mean()), "delta_sample_sd": float(delta.std(ddof=1)),
                                 "wins_over_full": int((delta > 0).sum()), "runs": 5},
        "all_input_hashes_unchanged": True, "n_test_episodes": 6,
        "test_subsets": {name: int(mask.sum()) for name, mask in subset_masks.items()},
        "uncertainty_note": "SD is between seeds, not an independent sampling confidence interval.",
    }
    (output / "RESULT_VERIFICATION.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(summary[summary.subset.isin(["all", "transition", "stable", "exact_5_min", "other_horizons"])].to_string(index=False))
    print("Ablation delta:", state["bookkeeping_ablation"])
    print("PASS: every stored test/validation metric independently recomputed; all five seeds and source hashes checked.")


if __name__ == "__main__":
    main()
