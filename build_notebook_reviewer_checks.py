"""Bangun notebook Kaggle untuk uji reviewer; tidak menjalankan training saat builder dijalankan."""
import argparse
import ast
import json
from pathlib import Path

SETUP = r'''
from pathlib import Path
import hashlib, json, platform, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

CONFIG = globals().get("REVIEWER_CONFIG", {
    "input": "/kaggle/input/REPLACE_WITH_DATASET_SLUG",
    "schema": "/kaggle/input/REPLACE_WITH_DATASET_SLUG/feature_columns.json",
    "output": "/kaggle/working/reviewer_checks", "threads": 2,
})
INPUT, OUTPUT = Path(CONFIG["input"]), Path(CONFIG["output"])
SCHEMA = Path(CONFIG["schema"])
assert INPUT.is_dir(), "Set INPUT to the uploaded evidence dataset; do not use test data for tuning."
assert sklearn.__version__ == "1.6.1", "Baseline reproduction requires scikit-learn 1.6.1."
assert not OUTPUT.exists(), "Use a fresh output path; do not overwrite an earlier run."
OUTPUT.mkdir()
FEATURES = json.loads(SCHEMA.read_text())
tf.config.threading.set_intra_op_parallelism_threads(CONFIG["threads"])
tf.config.threading.set_inter_op_parallelism_threads(CONFIG["threads"])
tf.config.experimental.enable_op_determinism()
BOOKKEEPING = ["gap_to_prev_min", "pos_in_episode", "n_source_files", "n_sessions", "n_frames"]
SEEDS = [42, 123, 7, 2024, 999]
LABELS = [0, 1, 2]
assert len(FEATURES) == 46 and all(c in FEATURES for c in BOOKKEEPING)
data = {}
for split in ("train", "val", "test"):
    data[split] = pd.read_csv(INPUT / f"phase5_{split}_labeled.csv", parse_dates=["interval_start"])
    data[split] = data[split].sort_values(["episode_id", "interval_start"]).reset_index(drop=True)
    assert not data[split].duplicated(["episode_id", "interval_start"]).any()
    assert np.isfinite(data[split][FEATURES].to_numpy()).all()
    assert set(data[split].density_label_encoded).issubset(LABELS)
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert set(data[a].episode_id).isdisjoint(data[b].episode_id)

def sequences(df):
    X, y, metadata = [], [], []
    for episode, group in df.groupby("episode_id", sort=False):
        features = group[FEATURES].to_numpy(dtype=np.float32)
        labels = group.density_label_encoded.to_numpy(dtype=np.int64)
        for i in range(6, len(group)):
            X.append(features[i-6:i])
            y.append(labels[i])
            gap = (group.interval_start.iloc[i] - group.interval_start.iloc[i-1]).total_seconds()/60
            metadata.append(dict(episode_id=episode, target_time=str(group.interval_start.iloc[i]),
                location=group.location.iloc[i], observed_label=int(labels[i-1]),
                target_label=int(labels[i]), gap_minutes=gap,
                transition=bool(labels[i-1] != labels[i])))
    return np.asarray(X, dtype=np.float32), np.asarray(y), pd.DataFrame(metadata)

seq = {s: sequences(df) for s, df in data.items()}
assert [len(seq[s][1]) for s in ("train", "val", "test")] == [1734, 114, 267]
manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [SCHEMA] + [INPUT/f"phase5_{s}_labeled.csv" for s in data]}
(OUTPUT/"input_manifest.json").write_text(json.dumps(dict(hashes=manifest, python=platform.python_version(),
    sklearn=sklearn.__version__, tensorflow=tf.__version__, keras=tf.keras.__version__,
    numpy=np.__version__, pandas=pd.__version__, seeds=SEEDS, config=CONFIG,
    devices=[d.name for d in tf.config.list_physical_devices()], deterministic_ops=True), indent=2))
seq["test"][2].to_csv(OUTPUT/"test_sequence_ids.csv", index=False)
seq["val"][2].to_csv(OUTPUT/"validation_sequence_ids.csv", index=False)
print("Inputs verified: 1734/114/267 sequences; starting baseline gate.", flush=True)
'''
RF = r'''
metric_rows, predictions = [], []
Xtrain, ytrain, _ = seq["train"]
Xtest, ytest, meta = seq["test"]

def score(model, seed, pred):
    masks = {"all": np.ones(len(ytest), dtype=bool),
             "exact_5_min": np.isclose(meta.gap_minutes, 5),
             "other_horizons": ~np.isclose(meta.gap_minutes, 5),
             "transition": meta.transition.to_numpy(),
             "stable": ~meta.transition.to_numpy(),
             "transition_exact_5_min": meta.transition.to_numpy() & np.isclose(meta.gap_minutes, 5)}
    for name, mask in masks.items():
        n = int(mask.sum())
        metric_rows.append(dict(model=model, seed=seed, subset=name, n=n,
            n_episodes=int(meta.loc[mask, "episode_id"].nunique()),
            low_support=int((ytest[mask] == 0).sum()), medium_support=int((ytest[mask] == 1).sum()),
            high_support=int((ytest[mask] == 2).sum()),
            accuracy=accuracy_score(ytest[mask], pred[mask]) if n else None,
            macro_f1_fixed3=f1_score(ytest[mask], pred[mask], labels=LABELS,
                average="macro", zero_division=0) if n else None))
    frame = meta.copy()
    frame["model"], frame["seed"], frame["prediction"] = model, seed, pred
    predictions.append(frame)

full_scores = []
for seed in SEEDS:
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
        class_weight="balanced", random_state=seed, n_jobs=2)
    model.fit(Xtrain[:, -1, :], ytrain)
    pred = model.predict(Xtest[:, -1, :])
    full_scores.append(f1_score(ytest, pred, labels=LABELS, average="macro"))
    score("RF_full", seed, pred)
    print(f"RF full seed={seed}: test macro-F1={full_scores[-1]:.6f}", flush=True)
assert f"{np.mean(full_scores):.4f}" == "0.7223", full_scores
assert f"{np.std(full_scores, ddof=1):.4f}" == "0.0075", full_scores
assert f"{full_scores[0]:.4f}" == "0.7201", full_scores
(OUTPUT/"rf_baseline_gate.json").write_text(json.dumps(dict(
    seeds=SEEDS, macro_f1=full_scores, mean=float(np.mean(full_scores)),
    sample_sd=float(np.std(full_scores, ddof=1)), status="PASS"), indent=2))

keep = [i for i,c in enumerate(FEATURES) if c not in BOOKKEEPING]
assert len(keep) == 41
for seed in SEEDS:
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
        class_weight="balanced", random_state=seed, n_jobs=2)
    model.fit(Xtrain[:, -1, keep], ytrain)
    pred = model.predict(Xtest[:, -1, keep])
    score("RF_without_bookkeeping", seed, pred)
    print(f"RF without bookkeeping seed={seed}: test macro-F1={f1_score(ytest, pred, labels=LABELS, average='macro'):.6f}", flush=True)
score("persistence", -1, meta.observed_label.to_numpy())
assert np.all(meta.observed_label.to_numpy()[meta.transition] != ytest[meta.transition])
pd.DataFrame(metric_rows).to_csv(OUTPUT/"rf_and_persistence_metrics.csv", index=False)
pd.concat(predictions, ignore_index=True).to_csv(OUTPUT/"rf_and_persistence_predictions.csv", index=False)
print("Baseline reproduced. Ablation removes five explicit bookkeeping columns only; time/location/count proxies remain.")
'''
NEURAL = r'''
# Hanya validasi memilih konfigurasi; test baru digunakan sesudah seluruh pilihan terkunci.
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

scaler = StandardScaler().fit(data["train"][FEATURES].to_numpy(dtype=np.float32))
scaled = {s: scaler.transform(X.reshape(-1, 46)).reshape(X.shape).astype(np.float32)
          for s,(X,_,_) in seq.items()}
weights = compute_class_weight("balanced", classes=np.array(LABELS), y=seq["train"][1])
class_weight = dict(zip(LABELS, weights))
GRID = [
    dict(filters=64, units=32, dropout=0.3, lr=1e-3),
    dict(filters=32, units=16, dropout=0.3, lr=1e-3),
    dict(filters=64, units=32, dropout=0.3, lr=3e-4),
]
MAX_EPOCHS, PATIENCE = 100, 10

def network(kind, cfg):
    layers = [keras.layers.Input((6, 46)), keras.layers.Conv1D(cfg["filters"], 3, padding="same", activation="relu"),
              keras.layers.BatchNormalization()]
    if kind == "CNN":
        layers.extend([keras.layers.Conv1D(cfg["units"], 3, padding="same", activation="relu"),
                       keras.layers.GlobalAveragePooling1D()])
    elif kind == "CNN_LSTM":
        layers.append(keras.layers.LSTM(cfg["units"]))
    else:
        layers.append(keras.layers.Bidirectional(keras.layers.LSTM(cfg["units"])))
    layers.extend([keras.layers.Dense(32, activation="relu"), keras.layers.Dropout(cfg["dropout"]),
                   keras.layers.Dense(3, activation="softmax")])
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"]), loss="sparse_categorical_crossentropy")
    return model

def fit_candidate(kind, cfg, seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = network(kind, cfg)
    options = tf.data.Options()
    options.threading.private_threadpool_size = CONFIG["threads"]
    options.threading.max_intra_op_parallelism = CONFIG["threads"]
    train = tf.data.Dataset.from_tensor_slices((scaled["train"], seq["train"][1]))
    train = train.shuffle(len(seq["train"][1]), seed=seed, reshuffle_each_iteration=True).batch(32).with_options(options)
    validation = tf.data.Dataset.from_tensor_slices((scaled["val"], seq["val"][1])).batch(32).with_options(options)
    history = model.fit(train, validation_data=validation,
        epochs=MAX_EPOCHS, class_weight=class_weight, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)])
    pred = np.argmax(model(scaled["val"], training=False).numpy(), axis=1)
    value = f1_score(seq["val"][1], pred, labels=LABELS, average="macro", zero_division=0)
    epochs = len(history.history["loss"])
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    return model, value, epochs, best_epoch, pred, history.history

trials, chosen, val_predictions = [], {}, []
history_dir = OUTPUT/"training_histories"
history_dir.mkdir()
for kind in ("CNN", "CNN_LSTM", "CNN_BiLSTM"):
    values = []
    for index, cfg in enumerate(GRID):
        started = time.monotonic()
        model, f1, epochs, best_epoch, pred, history = fit_candidate(kind, cfg, 42)
        values.append(f1)
        trials.append(dict(model=kind, candidate=index, validation_macro_f1=f1, epochs=epochs,
                           best_epoch=best_epoch, seconds=time.monotonic()-started, **cfg))
        frame = seq["val"][2].copy()
        frame["model"], frame["candidate"], frame["prediction"] = kind, index, pred
        val_predictions.append(frame)
        (history_dir/f"search_{kind}_{index}.json").write_text(json.dumps(history))
        pd.DataFrame(trials).to_csv(OUTPUT/"neural_validation_search.csv", index=False)
        pd.concat(val_predictions, ignore_index=True).to_csv(OUTPUT/"validation_search_predictions.csv", index=False)
        print(f"VALIDATION ONLY {kind} candidate={index} macro-F1={f1:.6f} epochs={epochs} best={best_epoch}", flush=True)
    chosen[kind] = int(np.argmax(values))  # Tie: first predeclared candidate, never test performance.
pd.DataFrame(trials).to_csv(OUTPUT/"neural_validation_search.csv", index=False)
(OUTPUT/"locked_neural_selection.json").write_text(json.dumps(dict(grid=GRID, chosen=chosen,
    selection="validation macro-F1, seed42, fixed 3 classes", maximum_epochs=MAX_EPOCHS,
    patience=PATIENCE, warning="Small validation set remains; this is bounded sensitivity, not exhaustive tuning."), indent=2))
print("All configuration choices locked using validation only:", chosen, flush=True)
test_training = []
for kind, index in chosen.items():
    for seed in SEEDS:
        for candidate in sorted({0, index}):
            model, val_f1, epochs, best_epoch, _, history = fit_candidate(kind, GRID[candidate], seed)
            pred = np.argmax(model(scaled["test"], training=False).numpy(), axis=1)
            arm_names = []
            if candidate == 0:
                arm_names.append(kind+"_default_cpu")
            if candidate == index:
                arm_names.append(kind+"_validation_selected")
            for arm in arm_names:
                score(arm, seed, pred)
            test_training.append(dict(model=kind, candidate=candidate, seed=seed,
                validation_macro_f1=val_f1, epochs=epochs, best_epoch=best_epoch))
            (history_dir/f"evaluation_{kind}_{candidate}_{seed}.json").write_text(json.dumps(history))
            model.save(OUTPUT/f"{kind}_candidate{candidate}_seed{seed}.keras")
            pd.DataFrame(metric_rows).to_csv(OUTPUT/"all_subgroup_metrics.csv", index=False)
            pd.concat(predictions, ignore_index=True).to_csv(OUTPUT/"all_predictions.csv", index=False)
            pd.DataFrame(test_training).to_csv(OUTPUT/"neural_evaluation_training.csv", index=False)
            print(f"LOCKED EVALUATION {kind} candidate={candidate} seed={seed} test macro-F1="
                  f"{f1_score(ytest, pred, labels=LABELS, average='macro'):.6f}", flush=True)
pd.DataFrame(metric_rows).to_csv(OUTPUT/"all_subgroup_metrics.csv", index=False)
pd.concat(predictions, ignore_index=True).to_csv(OUTPUT/"all_predictions.csv", index=False)
print("Report complete seeds, supports and paired differences, not a chosen best test seed.")
print("These post-review analyses are exploratory: same known test set; no new external validation or HCI user study.")
'''


def build(destination):
    cells = []
    for title, code in (("Input, provenance and episode-local sequence construction", SETUP),
                        ("Gated RF bookkeeping ablation and transition/horizon evaluation", RF),
                        ("Bounded validation-only neural configuration sensitivity", NEURAL)):
        ast.parse(code)
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## {title}\n"]})
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": code.strip().splitlines(keepends=True)})
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    destination.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    assert not args.destination.exists(), "Do not overwrite an existing notebook."
    build(args.destination)
    print("Authored unexecuted Kaggle notebook. No training, prediction or new result generated locally.")
