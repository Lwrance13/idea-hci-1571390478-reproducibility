"""Jalankan engine builder yang sama secara lokal dengan batas thread dan direktori baru."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment: {output}")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = str(args.threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.stdout.reconfigure(encoding="utf-8", errors="strict")
    import build_notebook_reviewer_checks as experiment

    context = {"REVIEWER_CONFIG": {
        "input": str(root / "artifacts"),
        "schema": str(root / "backend" / "phase6_best_model" / "feature_columns.json"),
        "output": str(output), "threads": args.threads,
    }}
    record = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "execution": "local CPU; user-approved; exploratory post-review",
        "selection_protocol": "9 candidate fits on validation only; lock all choices before neural test scoring; "
                              "5 matched seeds for selected and default CPU arms",
        "resource_limits": {"threads": args.threads, "gpu": False},
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        (Path(__file__), root / "build_notebook_reviewer_checks.py")},
    }
    try:
        exec(compile(experiment.SETUP, "reviewer_setup", "exec"), context)
        (output / "RUN_STATUS.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        exec(compile(experiment.RF, "reviewer_rf", "exec"), context)
        exec(compile(experiment.NEURAL, "reviewer_neural", "exec"), context)
    except BaseException:
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
        if output.exists():
            (output / "RUN_STATUS.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise
    record["status"] = "completed"
    record["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "RUN_STATUS.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Completed actual experiment outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
