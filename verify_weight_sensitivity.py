"""Audit ulang CSV sensitivitas tanpa melatih ulang model."""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def manifest_path(root, name):
    return root.joinpath(*PureWindowsPath(name).parts)


def verify(root, output):
    status = json.loads((output / "RUN_STATUS.json").read_text())
    assert status["status"] == "completed" and status["rf_fits"] == 40
    manifest = json.loads((output / "manifest.json").read_text())
    for name, expected in manifest["input_and_code_sha256"].items():
        assert hashlib.sha256(manifest_path(root, name).read_bytes()).hexdigest() == expected, name
    summary = pd.read_csv(output / "summary.csv")
    labels = pd.read_csv(output / "interval_labels.csv", parse_dates=["interval_start"])
    predictions = pd.read_csv(output / "predictions.csv")
    recorded = pd.read_csv(output / "metrics.csv")
    distributions = pd.read_csv(output / "label_distributions.csv")
    assert len(summary) == 8 and len(predictions) == 8 * 6 * 267
    assert len(recorded) == 8 * 6 * 6 and len(distributions) == 8 * 3 * 2
    assert not predictions.duplicated(["scenario", "model", "seed", "episode_id", "target_time"]).any()
    source = {s: pd.read_csv(root / "artifacts" / f"phase5_{s}_labeled.csv",
                            parse_dates=["interval_start"]).sort_values(
                                ["episode_id", "interval_start"]).reset_index(drop=True)
              for s in ("train", "val", "test")}
    for row in summary.itertuples(index=False):
        weights = manifest["scenarios"][row.scenario]
        scored = {}
        for split, original in source.items():
            score = sum(w * original[c] for w, c in zip(
                weights, ["Vehicles", "Trucks", "Motorcycles", "Scooters"]))
            scored[split] = score
        thresholds = scored["train"].quantile([0.33, 0.67]).to_numpy()
        np.testing.assert_allclose(thresholds, [row.p33, row.p67], rtol=0, atol=1e-12)
        for split, original in source.items():
            expected = np.select([scored[split] <= thresholds[0],
                                  scored[split] <= thresholds[1]], [0, 1], default=2)
            saved = labels[(labels.scenario == row.scenario) & (labels.split == split)].reset_index(drop=True)
            assert len(saved) == len(original)
            pd.testing.assert_frame_equal(saved[["episode_id", "interval_start"]],
                                          original[["episode_id", "interval_start"]])
            np.testing.assert_allclose(saved.density_score, scored[split], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(saved.density_label_encoded, expected)
            original_labels = original.density_label_encoded.to_numpy()
            eligible = original.groupby("episode_id", sort=False).cumcount().to_numpy() >= 6
            for unit, mask in (("interval", np.ones(len(original), dtype=bool)),
                               ("sequence_target", eligible)):
                dist = distributions[(distributions.scenario == row.scenario) &
                                     (distributions.split == split) & (distributions.unit == unit)].iloc[0]
                y, old = expected[mask], original_labels[mask]
                assert dist.n == len(y) and dist.changed == int((y != old).sum())
                np.testing.assert_allclose(dist.changed_pct, 100 * (y != old).mean(), atol=1e-12)
                matrix = confusion_matrix(old, y, labels=[0, 1, 2])
                for c in range(3):
                    assert dist[f"class_{c}"] == int((y == c).sum())
                    for d in range(3):
                        assert dist[f"from_{c}_to_{d}"] == matrix[c, d]
            if split == "test":
                pred = predictions[predictions.scenario == row.scenario].copy()
                lookup = dict(zip(zip(original.episode_id, original.interval_start.astype(str)), expected))
                assert len(set(zip(pred.episode_id, pred.target_time))) == 267
                assert set(zip(pred.episode_id, pred.target_time)) == set(
                    zip(original.loc[eligible, "episode_id"], original.loc[eligible, "interval_start"].astype(str)))
                for when in ("target", "observed"):
                    np.testing.assert_array_equal(pred[f"{when}_label"],
                        [lookup[key] for key in zip(pred.episode_id, pred[f"{when}_time"])])
                gap = (pd.to_datetime(pred.target_time) - pd.to_datetime(pred.observed_time)).dt.total_seconds() / 60
                np.testing.assert_array_equal(pred.gap_minutes, gap)
                np.testing.assert_array_equal(pred.transition, pred.observed_label != pred.target_label)
                persistence = pred[pred.model == "persistence"]
                np.testing.assert_array_equal(persistence.prediction, persistence.observed_label)
                assert len(persistence) == 267
                assert row.transitions == int(persistence.transition.sum())
                assert row.stable == int((~persistence.transition).sum())
    for row in recorded.itertuples(index=False):
        p = predictions[(predictions.scenario == row.scenario) &
                        (predictions.model == row.model) & (predictions.seed == row.seed)]
        if row.subset == "exact_5_min":
            p = p[p.gap_minutes == 5]
        elif row.subset == "other_horizons":
            p = p[p.gap_minutes != 5]
        elif row.subset == "transition":
            p = p[p.transition]
        elif row.subset == "stable":
            p = p[~p.transition]
        elif row.subset == "transition_exact_5_min":
            p = p[p.transition & (p.gap_minutes == 5)]
        else:
            assert row.subset == "all"
        assert row.n == len(p) and row.n_episodes == p.episode_id.nunique()
        if len(p):
            scores = f1_score(p.target_label, p.prediction, labels=[0, 1, 2], average=None, zero_division=0)
            np.testing.assert_allclose(row.macro_f1, scores.mean(), atol=1e-12)
            np.testing.assert_allclose(row.accuracy, accuracy_score(p.target_label, p.prediction), atol=1e-12)
            for c in range(3):
                assert getattr(row, f"support_{c}") == int((p.target_label == c).sum())
                np.testing.assert_allclose(getattr(row, f"f1_{c}"), scores[c], atol=1e-12)
    for row in summary.itertuples(index=False):
        m = recorded[(recorded.scenario == row.scenario) & (recorded.subset == "all")]
        rf = m[m.model == "RF"].set_index("seed").loc[manifest["seeds"], "macro_f1"]
        p = m[m.model == "persistence"].macro_f1.item()
        np.testing.assert_allclose([row.rf_mean, row.rf_sd, row.persistence, row.margin],
                                  [rf.mean(), rf.std(ddof=1), p, rf.mean() - p], atol=1e-12)
        assert row.seeds_above_persistence == int((rf > p).sum())
    result = dict(status="PASS", input_hashes_verified=True, predictions_checked=len(predictions),
                  metric_rows_recomputed=len(recorded), label_distribution_rows_recomputed=len(distributions),
                  interval_labels_recomputed=len(labels), original_target_ids_preserved=True,
                  rf_fits=40, all_eight_scenarios_reported=True,
                  scooter_nonzero_intervals={s: int((d.Scooters != 0).sum()) for s, d in source.items()})
    (output / "AUDIT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.root.resolve(), args.output.resolve())
