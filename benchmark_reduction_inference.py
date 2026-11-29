"""Benchmark feature transforms and BP predictions on the fixed validation split.

Run after activating the project's pytorch Conda environment. This measures
validation feature transformation separately from model prediction; it does not
change model weights or metrics.json files.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
import torch

import model_config as C
from models.bp import BPNet
from models.data import load_splits
from models.features import corpus_cache_key, tokenize_corpus
from models.runs import load_json
from models.trainer import predict


def main() -> None:
    torch.set_num_threads(20)
    splits = load_splits(verify=True, splits=("val",))
    texts, _, _ = splits["val"]
    tokens = tokenize_corpus(texts, corpus_cache_key(texts) + "_val")
    rows = []
    run_root = C.RESULT_DIR / "reduction_timing_seed47"

    for exp in C.EXPERIMENTS:
        exp_rows = []
        run_name = f"{exp['id']}_s47"
        run_dir = run_root / run_name
        if not (run_dir / "metrics.json").exists():
            raise FileNotFoundError(f"Missing timing run: {run_name}")

        payload = load_json(run_dir / "metrics.json")
        with open(run_dir / "feature_builder.pkl", "rb") as f:
            builder = pickle.load(f)
        t0 = time.perf_counter()
        X_val = builder.transform(tokens)
        feature_sec = time.perf_counter() - t0

        arch = payload["model"]
        model = BPNet(arch["input_dim"], arch["hidden_dim"],
                      arch["output_dim"], arch["dropout"])
        state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        with torch.inference_mode():
            predict(model, X_val)  # warm-up
        samples = []
        for _ in range(20):
            t0 = time.perf_counter()
            with torch.inference_mode():
                predict(model, X_val)
            samples.append(time.perf_counter() - t0)
        exp_rows.append({
            "run_id": run_name,
            "feature_transform_val_sec": feature_sec,
            "predict_val_median_sec": float(np.median(samples)),
            "predict_val_mean_sec": float(np.mean(samples)),
            "predict_ms_per_article": float(np.median(samples) * 1000 / len(texts)),
            "val_rows": len(texts),
        })

        frame = pd.DataFrame(exp_rows)
        rows.append({
            "experiment_id": exp["id"],
            "timing_seed": 47,
            "val_rows": int(frame["val_rows"].iloc[0]),
            "feature_transform_val_sec_mean": frame["feature_transform_val_sec"].mean(),
            "predict_val_median_sec_mean": frame["predict_val_median_sec"].mean(),
            "predict_ms_per_article_mean": frame["predict_ms_per_article"].mean(),
            "torch_threads": torch.get_num_threads(),
            "device": "CPU",
        })
        print(rows[-1], flush=True)

    out = C.RESULT_DIR / "reduction_inference_benchmark.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
