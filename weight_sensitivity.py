"""Sensitivitas bobot target; W0 wajib cocok sebelum tujuh skenario alternatif."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import traceback

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

SEEDS = [42, 123, 7, 2024, 999]
LABELS = [0, 1, 2]
VEHICLES = ["Vehicles", "Trucks", "Motorcycles", "Scooters"]
SCENARIOS = {
    "W0": [1.0, 2.0, 0.5, 0.4],
    "W1": [1.0, 1.6, 0.5, 0.4],
    "W2": [1.0, 2.4, 0.5, 0.4],
    "W3": [1.0, 2.0, 0.4, 0.4],
    "W4": [1.0, 2.0, 0.6, 0.4],
    "W5": [1.0, 2.0, 0.5, 0.32],
    "W6": [1.0, 2.0, 0.5, 0.48],
    "W7": [1.0, 1.0, 1.0, 1.0],
}
INTERVAL_COUNTS = {"train": 1866, "val": 144, "test": 314}
SEQUENCE_COUNTS = {"train": 1734, "val": 114, "test": 267}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sequences(frame, features):
    inputs, metadata = [], []
    for episode, group in frame.groupby("episode_id", sort=False):
        values = group[features].to_numpy(dtype=np.float32)
        for i in range(6, len(group)):
            history = group.iloc[i - 6:i]
            observed, target = group.iloc[i - 1], group.iloc[i]
            assert (history.interval_start < target.interval_start).all()
            inputs.append(values[i - 1])
            metadata.append({
                "episode_id": episode, "location": target.location,
                "history_start": str(history.interval_start.iloc[0]),
                "observed_time": str(observed.interval_start),
                "target_time": str(target.interval_start),
                "observed_label": int(observed.density_label_encoded),
                "target_label": int(target.density_label_encoded),
                "gap_minutes": (target.interval_start - observed.interval_start).total_seconds() / 60,
                "transition": bool(observed.density_label_encoded != target.density_label_encoded),
            })
    return np.asarray(inputs, dtype=np.float32), pd.DataFrame(metadata)


def metrics(scenario, model, seed, meta, predictions):
    exact = meta.gap_minutes.to_numpy() == 5
    transition = meta.transition.to_numpy()
    masks = {"all": np.ones(len(meta), dtype=bool), "exact_5_min": exact,
             "other_horizons": ~exact, "transition": transition, "stable": ~transition,
             "transition_exact_5_min": transition & exact}
    result = []
    for subset, mask in masks.items():
        y, pred = meta.target_label.to_numpy()[mask], predictions[mask]
        row = dict(scenario=scenario, model=model, seed=seed, subset=subset,
                   n=int(mask.sum()), n_episodes=int(meta.loc[mask, "episode_id"].nunique()))
        if len(y):
            row.update(macro_f1=f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
                       accuracy=accuracy_score(y, pred))
            per_class = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
        else:
            row.update(macro_f1=None, accuracy=None)
            per_class = [None] * 3
        for label, value in zip(LABELS, per_class):
            row[f"support_{label}"] = int((y == label).sum())
            row[f"f1_{label}"] = value
        result.append(row)
    return result


def run(root, output):
    assert sklearn.__version__ == "1.6.1", sklearn.__version__
    schema = root / "backend" / "phase6_best_model" / "feature_columns.json"
    features = json.loads(schema.read_text())
    assert len(features) == 46 and [c for c in features if "density_score" in c] == ["density_score"]
    files = {s: root / "artifacts" / f"phase5_{s}_labeled.csv" for s in INTERVAL_COUNTS}
    ref_dir = root / "artifacts" / "reviewer_checks_cpu_20261215"
    ref_metrics_path = root / "artifacts" / "phase6_rf_multiseed.csv"
    ref_predictions_path = ref_dir / "rf_and_persistence_predictions.csv"
    reference_paths = [ref_metrics_path, ref_predictions_path,
                       ref_dir / "test_sequence_ids.csv", ref_dir / "validation_sequence_ids.csv",
                       root / "artifacts" / "phase5_thresholds.json"]
    inputs = [schema, *files.values(), *reference_paths, Path(__file__).resolve()]
    hashes = {str(p.relative_to(root)): digest(p) for p in inputs}
    write_json(output / "manifest.json", {
        "input_and_code_sha256": hashes, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "seeds": SEEDS, "scenarios": SCENARIOS, "percentiles": [33, 67],
        "execution": "user-approved local CPU, at most two threads; no GPU or neural fits",
        "target": "next recorded interval; original episode-local six-input eligibility",
        "rf": dict(n_estimators=300, min_samples_leaf=2, max_depth=None,
                   class_weight="balanced", n_jobs=2, feature_dtype="float32", scaling=False),
    })
    original = {}
    for split, path in files.items():
        df = pd.read_csv(path, parse_dates=["interval_start"])
        df = df.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)
        assert len(df) == INTERVAL_COUNTS[split]
        assert not df.duplicated(["episode_id", "interval_start"]).any()
        assert np.isfinite(df[features].to_numpy()).all()
        assert (df[VEHICLES].to_numpy() >= 0).all()
        original[split] = df
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(original[a].episode_id).isdisjoint(original[b].episode_id)
    original_seq = {s: sequences(df, features) for s, df in original.items()}
    for split, (_, meta) in original_seq.items():
        assert len(meta) == SEQUENCE_COUNTS[split]
        if split != "train":
            name = "validation" if split == "val" else "test"
            ref = pd.read_csv(ref_dir / f"{name}_sequence_ids.csv")
            pd.testing.assert_frame_equal(meta[ref.columns], ref)
        meta.to_csv(output / f"{split}_sequence_ids.csv", index=False)
    ref_metrics = pd.read_csv(ref_metrics_path).set_index("seed")
    ref_predictions = pd.read_csv(ref_predictions_path)
    all_metrics, all_predictions, all_labels, distributions, summaries = [], [], [], [], []
    baseline_passed = False
    for scenario, weights in SCENARIOS.items():
        assert scenario == "W0" or baseline_passed, "W0 must pass before alternatives."
        data = {s: df.copy() for s, df in original.items()}
        for split, df in data.items():
            df["density_score"] = sum(w * df[c] for c, w in zip(VEHICLES, weights)).astype(float)
            unchanged = [c for c in features if c != "density_score"]
            pd.testing.assert_frame_equal(df[unchanged], original[split][unchanged])
            if scenario == "W0":
                np.testing.assert_allclose(df.density_score, original[split].density_score, rtol=0, atol=1e-12)
        thresholds = np.percentile(data["train"].density_score, [33, 67])
        valid = bool(thresholds[0] < thresholds[1])
        for split, df in data.items():
            df["density_label_encoded"] = np.searchsorted(thresholds, df.density_score, side="left")
            if scenario == "W0":
                np.testing.assert_array_equal(df.density_label_encoded, original[split].density_label_encoded)
            label_frame = df[["episode_id", "location", "interval_start", "density_score",
                              "density_label_encoded"]].copy()
            label_frame["original_label"] = original[split].density_label_encoded
            label_frame["scenario"], label_frame["split"] = scenario, split
            all_labels.append(label_frame)
            if split == "train":
                valid = valid and set(df.density_label_encoded) == set(LABELS)
        seq = {s: sequences(df, features) for s, df in data.items()}
        for split, (_, meta) in seq.items():
            identity = ["episode_id", "location", "history_start", "observed_time", "target_time", "gap_minutes"]
            pd.testing.assert_frame_equal(meta[identity], original_seq[split][1][identity])
            for unit, y, old in (
                ("interval", data[split].density_label_encoded.to_numpy(),
                 original[split].density_label_encoded.to_numpy()),
                ("sequence_target", meta.target_label.to_numpy(), original_seq[split][1].target_label.to_numpy()),
            ):
                row = dict(scenario=scenario, split=split, unit=unit, n=len(y),
                           p33=float(thresholds[0]), p67=float(thresholds[1]),
                           changed=int((y != old).sum()), changed_pct=100 * float((y != old).mean()))
                row.update({f"class_{c}": int((y == c).sum()) for c in LABELS})
                matrix = confusion_matrix(old, y, labels=LABELS)
                row.update({f"from_{i}_to_{j}": int(matrix[i, j]) for i in LABELS for j in LABELS})
                distributions.append(row)
        if not valid:
            raise ValueError(f"{scenario}: degenerate thresholds/classes: {thresholds.tolist()}; no fitting permitted.")
        if scenario == "W0":
            np.testing.assert_array_equal(thresholds, [2.5, 12.0])
            for split in seq:
                np.testing.assert_array_equal(seq[split][0], original_seq[split][0])
        Xtrain, train_meta = seq["train"]
        Xtest, meta = seq["test"]
        assert int((meta.gap_minutes == 5).sum()) == 214
        scenario_metrics, scenario_predictions = [], []
        persistence = meta.observed_label.to_numpy()
        models = [("persistence", -1, persistence)]
        f1s = []
        for seed in SEEDS:
            model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                                           class_weight="balanced", random_state=seed, n_jobs=2)
            model.fit(Xtrain, train_meta.target_label)
            pred = model.predict(Xtest)
            score = f1_score(meta.target_label, pred, labels=LABELS, average="macro", zero_division=0)
            f1s.append(float(score))
            if scenario == "W0":
                np.testing.assert_allclose(score, ref_metrics.loc[seed, "macro_f1"], rtol=0, atol=1e-12)
                old = ref_predictions[(ref_predictions.model == "RF_full") & (ref_predictions.seed == seed)]
                pd.testing.assert_frame_equal(meta[["episode_id", "target_time"]].reset_index(drop=True),
                                              old[["episode_id", "target_time"]].reset_index(drop=True))
                np.testing.assert_array_equal(pred, old.prediction)
            models.append(("RF", seed, pred))
            print(f"{scenario} seed={seed}: macro-F1={score:.10f}", flush=True)
        for model, seed, pred in models:
            scenario_metrics.extend(metrics(scenario, model, seed, meta, pred))
            frame = meta.copy()
            frame["scenario"], frame["model"], frame["seed"], frame["prediction"] = scenario, model, seed, pred
            scenario_predictions.append(frame)
        pf1 = f1_score(meta.target_label, persistence, labels=LABELS, average="macro", zero_division=0)
        if scenario == "W0":
            assert f"{np.mean(f1s):.4f}" == "0.7223" and f"{np.std(f1s, ddof=1):.4f}" == "0.0075"
            assert f"{f1s[0]:.4f}" == "0.7201" and f"{pf1:.4f}" == "0.7122"
            write_json(output / "W0_GATE.json", dict(status="PASS", thresholds=thresholds.tolist(),
                original_labels_and_float32_inputs_match=True, archived_sample_identities_match=True,
                all_five_seed_predictions_match=True, macro_f1=f1s,
                mean=float(np.mean(f1s)), sample_sd=float(np.std(f1s, ddof=1)), persistence=float(pf1)))
            baseline_passed = True
            print("W0 GATE PASS: thresholds, labels, identities, inputs and all five predictions match.", flush=True)
        summary = dict(scenario=scenario, vehicles=weights[0], trucks=weights[1], motorcycles=weights[2],
                       scooters=weights[3], p33=float(thresholds[0]), p67=float(thresholds[1]),
                       rf_mean=float(np.mean(f1s)), rf_sd=float(np.std(f1s, ddof=1)),
                       persistence=float(pf1), margin=float(np.mean(f1s) - pf1),
                       seeds_above_persistence=int((np.array(f1s) > pf1).sum()),
                       transitions=int(meta.transition.sum()), stable=int((~meta.transition).sum()))
        summaries.append(summary)
        all_metrics.extend(scenario_metrics)
        all_predictions.extend(scenario_predictions)
        pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
        pd.DataFrame(all_metrics).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(distributions).to_csv(output / "label_distributions.csv", index=False)
        pd.concat(all_predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
        pd.concat(all_labels, ignore_index=True).to_csv(output / "interval_labels.csv", index=False)
        print(f"{scenario}: {summary['rf_mean']:.4f} +/- {summary['rf_sd']:.4f}; "
              f"persistence={pf1:.4f}; margin={summary['margin']:+.4f}", flush=True)
    assert len(summaries) == 8 and len(all_predictions) == 48
    assert all(digest(root / name) == value for name, value in hashes.items())
    return {"rf_fits": 40, "persistence_evaluations": 8, "W0_gate": "PASS",
            "input_hashes_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "RUN_STATUS.json", status)
    try:
        with threadpool_limits(limits=2):
            status.update(run(args.root.resolve(), output))
    except BaseException:
        status.update(status="failed", error=traceback.format_exc())
        write_json(output / "RUN_STATUS.json", status)
        raise
    status.update(status="completed", completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "RUN_STATUS.json", status)
    print("Completed 40 RF fits; no neural models or production artefacts changed.", flush=True)


if __name__ == "__main__":
    main()
