#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as rt
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from train import FEATURES, fit_model, load_xy, split_data

INPUT_NAME = "float_input"


def load_or_train(pipeline_path, data_path, seed=42):
    path = Path(pipeline_path)
    if path.exists():
        return joblib.load(path)
    X, y = load_xy(data_path)
    X_train, _, y_train, _ = split_data(X, y, seed=seed)
    pipe = fit_model(X_train, y_train, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return pipe


def to_onnx(pipe):
    return convert_sklearn(
        pipe,
        initial_types=[(INPUT_NAME, FloatTensorType([None, len(FEATURES)]))],
        options={id(pipe): {"zipmap": False}},
    )


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def session(onnx_path):
    return rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def onnx_predict(sess, X):
    name = sess.get_inputs()[0].name
    arr = X.to_numpy(dtype=np.float32) if hasattr(X, "to_numpy") else np.asarray(X, dtype=np.float32)
    return sess.run(None, {name: arr})


def sample_row(data_path):
    X, _ = load_xy(data_path)
    return X.iloc[[0]]


def verify(pipe, sess, X, atol=1e-5):
    sk_proba = pipe.predict_proba(X)
    on_label, on_proba = onnx_predict(sess, X)
    max_abs = float(np.max(np.abs(sk_proba - on_proba)))
    if max_abs > atol or not np.array_equal(pipe.predict(X), on_label):
        raise SystemExit(f"ONNX mismatch: max_abs={max_abs}")
    return max_abs


def metadata(pipe, sess, sample, max_abs):
    scaler, clf = pipe.named_steps["scaler"], pipe.named_steps["clf"]
    outputs = [o.name for o in sess.get_outputs()]
    proba = pipe.predict_proba(sample)[0]
    return {
        "features": FEATURES,
        "n_features": len(FEATURES),
        "class_labels": [int(c) for c in clf.classes_],
        "input_name": sess.get_inputs()[0].name,
        "output_label": outputs[0],
        "output_probabilities": outputs[1],
        "coefficients": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "reference": {
            "features": sample.iloc[0].tolist(),
            "probabilities": proba.tolist(),
            "predicted_class": int(pipe.predict(sample)[0]),
        },
        "onnx_max_abs_diff": max_abs,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Export the trained fraud pipeline to ONNX")
    p.add_argument("--pipeline", default="results/pipeline.joblib")
    p.add_argument("--data", default="creditcard.csv")
    p.add_argument("--output", default="models")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output)
    pipe = load_or_train(args.pipeline, args.data, args.seed)
    onnx_path = write_bytes(out / "model.onnx", to_onnx(pipe).SerializeToString())
    sess = session(onnx_path)
    sample = sample_row(args.data)
    max_abs = verify(pipe, sess, sample)
    write_json(out / "model.json", metadata(pipe, sess, sample, max_abs))
    print(json.dumps({"onnx": str(onnx_path), "max_abs_diff": max_abs}, indent=2))


if __name__ == "__main__":
    main()
