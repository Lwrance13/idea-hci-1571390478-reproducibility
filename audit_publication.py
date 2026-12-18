"""Audit identitas dan provenance publikasi tanpa melatih model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_weight_sensitivity import verify


def main():
    root = Path(__file__).resolve().parent
    output = root / "artifacts" / "weight_sensitivity_20261218"
    verify(root, output)
    manifest = json.loads((output / "manifest.json").read_text())
    seeds = [42, 123, 7, 2024, 999]
    assert manifest["seeds"] == seeds
    assert list(manifest["scenarios"]) == [f"W{i}" for i in range(8)]
    predictions = pd.read_csv(output / "predictions.csv")
    archived = pd.read_csv(
        root / "artifacts" / "reviewer_checks_cpu_20261215" / "rf_and_persistence_predictions.csv")
    identities = pd.read_csv(output / "test_sequence_ids.csv")
    id_columns = ["episode_id", "location", "history_start", "observed_time", "target_time"]
    source = pd.read_csv(root / "artifacts" / "phase5_test_labeled.csv").sort_values(
        ["episode_id", "interval_start"])
    expected = []
    for episode, rows in source.groupby("episode_id", sort=False):
        rows = rows.reset_index(drop=True)
        for i in range(6, len(rows)):
            expected.append({
                "episode_id": episode, "location": rows.loc[i, "location"],
                "history_start": rows.loc[i - 6, "interval_start"],
                "observed_time": rows.loc[i - 1, "interval_start"],
                "target_time": rows.loc[i, "interval_start"],
            })
    pd.testing.assert_frame_equal(identities[id_columns], pd.DataFrame(expected)[id_columns])
    for scenario, scenario_rows in predictions.groupby("scenario", sort=False):
        assert set(scenario_rows.model) == {"RF", "persistence"}
        assert set(scenario_rows.loc[scenario_rows.model == "RF", "seed"]) == set(seeds)
        assert set(scenario_rows.loc[scenario_rows.model == "persistence", "seed"]) == {-1}
        for (model, seed), rows in scenario_rows.groupby(["model", "seed"]):
            rows = rows.reset_index(drop=True)
            pd.testing.assert_frame_equal(rows[id_columns], identities[id_columns])
            assert set(rows.prediction).issubset({0, 1, 2})
            if scenario == "W0":
                reference_model = "RF_full" if model == "RF" else model
                reference = archived[(archived.model == reference_model) &
                                     (archived.seed == seed)].reset_index(drop=True)
                for column in ["episode_id", "target_time", "observed_label",
                               "target_label", "prediction"]:
                    np.testing.assert_array_equal(rows[column], reference[column])
    summary = pd.read_csv(output / "summary.csv").set_index("scenario")
    np.testing.assert_array_equal(summary.loc["W0", ["p33", "p67"]], [2.5, 12.0])
    for scenario, expected_values in {
        "W0": [0.7223, 0.0075, 0.7122],
        "W7": [0.6766, 0.0061, 0.6544],
    }.items():
        np.testing.assert_allclose(
            summary.loc[scenario, ["rf_mean", "rf_sd", "persistence"]].astype(float),
            expected_values, rtol=0, atol=0.00005)
    np.testing.assert_allclose(
        summary.loc[["W1", "W2"], "margin"], [-0.0022, -0.0044], rtol=0, atol=0.00005)
    inventory = json.loads((root / "SOURCE_INVENTORY.json").read_text())
    for item in inventory["files"]:
        expected_hash = item.get("publication_sha256", item["sha256"])
        assert hashlib.sha256((root / item["path"]).read_bytes()).hexdigest() == expected_hash, item["path"]
    report = {
        "status": "PASS", "new_training_fits": 0,
        "scenarios": 8, "rf_seeds": seeds,
        "all_history_observation_and_target_ids_checked": True,
        "all_W0_predictions_match_original_archive": True,
        "source_inventory_hashes_verified": len(inventory["files"]),
        "sensitivity_audit": json.loads((output / "AUDIT.json").read_text()),
        "native_Linux_execution": False,
        "note": "Publication preparation verification; not an independent full-paper rerun.",
    }
    (root / "PUBLICATION_AUDIT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
