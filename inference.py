"""
inference.py — Load a saved model and classify new traffic traces.

Usage:
  # Classify all CSVs in a folder using the best CNN model:
  python inference.py --model_path results/gh_both_numeric/models/cnn_best.keras \
                      --input_dir /path/to/csv_folder \
                      --traffic both --format numeric --input_dim 475

  # Classify a single CSV file:
  python inference.py --model_path results/ae_both_numeric/models/cnn_best.keras \
                      --input_file some_trace.csv \
                      --traffic both --format numeric --input_dim 475

  # Show top-K predictions:
  python inference.py --model_path results/ae_both_numeric/models/cnn_best.keras \
                      --input_file trace.csv --top_k 5 \
                      --traffic both --format numeric --input_dim 475

  # Batch inference with JSON output:
  python inference.py --model_path results/gh_both_numeric/models/cnn_best.keras \
                      --input_dir data/google_home/closed_world/gamma_100/gamma/1 \
                      --traffic both --format numeric --input_dim 475 --output results/predictions.json

  # Ensemble inference (provide all 3 model paths):
  python inference.py --ensemble \
                      --cnn_path results/ae_both_numeric/models/cnn_best.keras \
                      --lstm_path results/ae_both_numeric/models/lstm_best.keras \
                      --sae_path results/ae_both_numeric/models/sae_best.keras \
                      --input_dir /path/to/csvs \
                      --traffic both --format numeric
"""

import argparse
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import keras
from utils.data_utils import (
    load_trace, traces_to_numeric, traces_to_binary, normalize_features,
)


def load_label_map(data_dir):
    """
    Build a label map from the training dataset directory.

    Returns
    -------
    label_map : dict  {int: str}
        Maps numeric label → voice command name.
    """
    file_entries = []
    folders = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))],
        key=lambda x: int(x) if x.isdigit() else x,
    )
    for folder in folders:
        folder_path = os.path.join(data_dir, folder)
        for fname in sorted(f for f in os.listdir(folder_path) if f.endswith(".csv")):
            if "_??_" in fname:
                question = fname.split("_??_")[0]
                file_entries.append(question)

    unique_questions = sorted(set(file_entries))
    return {i: q for i, q in enumerate(unique_questions)}


def load_input_traces(input_file=None, input_dir=None, traffic_mode="both"):
    """
    Load traces from a single CSV or a directory of CSVs.

    Returns
    -------
    traces : list of list[float]
    filenames : list of str
    """
    traces, filenames = [], []

    if input_file:
        trace = load_trace(input_file)
        if traffic_mode == "incoming":
            trace = [p for p in trace if p < 0]
        traces.append(trace)
        filenames.append(os.path.basename(input_file))

    elif input_dir:
        csv_files = sorted(
            f for f in os.listdir(input_dir) if f.endswith(".csv")
        )
        if not csv_files:
            # Check subdirectories (class folders)
            for sub in sorted(os.listdir(input_dir)):
                sub_path = os.path.join(input_dir, sub)
                if os.path.isdir(sub_path):
                    for f in sorted(os.listdir(sub_path)):
                        if f.endswith(".csv"):
                            csv_files.append(os.path.join(sub, f))

        for fname in csv_files:
            fpath = os.path.join(input_dir, fname)
            if not os.path.isfile(fpath):
                continue
            trace = load_trace(fpath)
            if not trace:
                continue
            if traffic_mode == "incoming":
                trace = [p for p in trace if p < 0]
            traces.append(trace)
            filenames.append(fname)

    return traces, filenames


def preprocess_traces(traces, input_dim, fmt="numeric", norm_method="standard"):
    """Convert raw traces to the feature matrix used during training."""
    if fmt == "numeric":
        X = traces_to_numeric(traces, input_dim)
    else:
        X = traces_to_binary(traces, input_dim)

    if norm_method is not None:
        X = normalize_features(X, method=norm_method)

    return X


def detect_model_type(model_path):
    """Guess model type from filename."""
    basename = os.path.basename(model_path).lower()
    if "cnn" in basename:
        return "cnn"
    elif "lstm" in basename:
        return "lstm"
    elif "sae" in basename:
        return "sae"
    return "unknown"


def prepare_input(X, model_type):
    """Reshape input for the specific model type (matching training)."""
    if model_type == "cnn":
        return X.reshape(X.shape[0], X.shape[1], 1)
    elif model_type == "lstm":
        return X.reshape(X.shape[0], X.shape[1], 1)
    else:  # sae — flat input
        return X


def predict(model, X, model_type, top_k=1):
    """
    Run inference and return predictions.

    Returns
    -------
    results : list of dict
        Each dict has: 'predicted_class', 'confidence', 'top_k' (optional)
    """
    X_input = prepare_input(X, model_type)
    proba = model.predict(X_input, verbose=0)
    results = []

    for i in range(len(proba)):
        pred_class = int(np.argmax(proba[i]))
        confidence = float(proba[i][pred_class])
        entry = {
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
        }
        if top_k > 1:
            top_indices = np.argsort(proba[i])[::-1][:top_k]
            entry["top_k"] = [
                {"class": int(idx), "confidence": round(float(proba[i][idx]), 4)}
                for idx in top_indices
            ]
        results.append(entry)

    return results, proba


def ensemble_predict(models, X_dict, top_k=1,
                     weights=None):
    """
    Weighted ensemble inference.

    Parameters
    ----------
    models : dict  {"cnn": model, "lstm": model, "sae": model}
    X_dict : dict  {"cnn": X_cnn, "lstm": X_lstm, "sae": X_sae}
    weights : list of float  [w_cnn, w_lstm, w_sae]
    """
    if weights is None:
        weights = [0.35, 0.35, 0.30]

    model_types = ["cnn", "lstm", "sae"]
    all_proba = []
    for mt, w in zip(model_types, weights):
        X_input = prepare_input(X_dict[mt], mt)
        proba = models[mt].predict(X_input, verbose=0)
        all_proba.append(proba * w)

    combined = sum(all_proba)
    results = []
    for i in range(len(combined)):
        pred_class = int(np.argmax(combined[i]))
        confidence = float(combined[i][pred_class])
        entry = {
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
        }
        if top_k > 1:
            top_indices = np.argsort(combined[i])[::-1][:top_k]
            entry["top_k"] = [
                {"class": int(idx), "confidence": round(float(combined[i][idx]), 4)}
                for idx in top_indices
            ]
        results.append(entry)

    return results, combined


def main():
    parser = argparse.ArgumentParser(
        description="Inference: Classify encrypted voice traffic traces "
                    "using saved models"
    )

    # Input
    parser.add_argument("--input_file", type=str, help="Path to a single CSV trace")
    parser.add_argument("--input_dir", type=str,
                        help="Directory of CSV traces (or with class subfolders)")
    parser.add_argument("--traffic", type=str, default="both",
                        choices=["both", "incoming"],
                        help="Traffic mode: 'both' or 'incoming'")
    parser.add_argument("--format", type=str, default="numeric",
                        choices=["numeric", "binary"],
                        help="Input format: 'numeric' or 'binary'")
    parser.add_argument("--input_dim", type=int, default=None,
                        help="Feature vector length (must match training). "
                             "Auto-detected from model if not set.")

    # Model
    parser.add_argument("--model_path", type=str,
                        help="Path to a saved .keras model file")
    parser.add_argument("--model_type", type=str, default=None,
                        choices=["cnn", "lstm", "sae"],
                        help="Model type (auto-detected from filename if not set)")

    # Ensemble
    parser.add_argument("--ensemble", action="store_true",
                        help="Run weighted ensemble (requires --cnn_path, --lstm_path, --sae_path)")
    parser.add_argument("--cnn_path", type=str, help="Path to saved CNN .keras model")
    parser.add_argument("--lstm_path", type=str, help="Path to saved LSTM .keras model")
    parser.add_argument("--sae_path", type=str, help="Path to saved SAE .keras model")
    parser.add_argument("--cnn_dim", type=int, default=475,
                        help="CNN input dimension (default: 475 for both-traffic)")
    parser.add_argument("--lstm_dim", type=int, default=350,
                        help="LSTM input dimension (default: 350 for both-traffic)")
    parser.add_argument("--sae_dim", type=int, default=425,
                        help="SAE input dimension (default: 425 for both-traffic)")

    # Label map
    parser.add_argument("--label_map", type=str, default=None,
                        help="Path to label_map.json (generated during training), "
                             "or path to the training dataset directory to auto-build it")

    # Output
    parser.add_argument("--top_k", type=int, default=1,
                        help="Show top-K predictions per trace (default: 1)")
    parser.add_argument("--output", type=str, default=None,
                        help="Save predictions to a JSON file")

    args = parser.parse_args()

    if not args.input_file and not args.input_dir:
        parser.error("Provide --input_file or --input_dir")
    if not args.model_path and not args.ensemble:
        parser.error("Provide --model_path or use --ensemble with model paths")

    norm_method = "standard" if args.format == "numeric" else None

    # ── Load label map ────────────────────────────────────
    label_map = None
    if args.label_map:
        if args.label_map.endswith(".json"):
            with open(args.label_map) as f:
                raw = json.load(f)
                label_map = {int(k): v for k, v in raw.items()}
        elif os.path.isdir(args.label_map):
            label_map = load_label_map(args.label_map)

    # ── Load traces ───────────────────────────────────────
    print(f"[*] Loading traces (traffic={args.traffic}, format={args.format})...")
    traces, filenames = load_input_traces(
        input_file=args.input_file,
        input_dir=args.input_dir,
        traffic_mode=args.traffic,
    )
    print(f"    Loaded {len(traces)} traces")

    if not traces:
        print("[!] No traces found. Check your input path.")
        return

    # ── Single model inference ────────────────────────────
    if not args.ensemble:
        model_type = args.model_type or detect_model_type(args.model_path)
        print(f"[*] Loading model: {args.model_path}  (type={model_type})")
        model = keras.models.load_model(args.model_path)

        # Auto-detect input_dim from model
        if args.input_dim is None:
            input_shape = model.input_shape
            if isinstance(input_shape, list):
                input_shape = input_shape[0]
            input_dim = input_shape[1] if input_shape[1] else 475
            print(f"    Auto-detected input_dim={input_dim} from model")
        else:
            input_dim = args.input_dim

        X = preprocess_traces(traces, input_dim, args.format, norm_method)
        print(f"    Feature matrix: {X.shape}")

        results, proba = predict(model, X, model_type, top_k=args.top_k)

    # ── Ensemble inference ────────────────────────────────
    else:
        if not all([args.cnn_path, args.lstm_path, args.sae_path]):
            parser.error("Ensemble requires --cnn_path, --lstm_path, --sae_path")

        print("[*] Loading ensemble models...")
        models = {
            "cnn": keras.models.load_model(args.cnn_path),
            "lstm": keras.models.load_model(args.lstm_path),
            "sae": keras.models.load_model(args.sae_path),
        }

        dims = {"cnn": args.cnn_dim, "lstm": args.lstm_dim, "sae": args.sae_dim}
        X_dict = {}
        for mt, dim in dims.items():
            X_dict[mt] = preprocess_traces(traces, dim, args.format, norm_method)
            print(f"    {mt.upper()}: input_dim={dim}, shape={X_dict[mt].shape}")

        results, proba = ensemble_predict(models, X_dict, top_k=args.top_k)

    # ── Display results ───────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  PREDICTIONS ({len(results)} traces)")
    print(f"{'='*70}")

    for i, (fname, res) in enumerate(zip(filenames, results)):
        cls = res["predicted_class"]
        conf = res["confidence"]
        label_str = f" ({label_map[cls]})" if label_map and cls in label_map else ""
        print(f"  [{i+1:4d}] {fname:50s} → class {cls:3d}{label_str}  conf={conf:.4f}")

        if args.top_k > 1 and "top_k" in res:
            for rank, entry in enumerate(res["top_k"], 1):
                tk_cls = entry["class"]
                tk_conf = entry["confidence"]
                tk_label = f" ({label_map[tk_cls]})" if label_map and tk_cls in label_map else ""
                print(f"         #{rank}: class {tk_cls:3d}{tk_label}  conf={tk_conf:.4f}")

    # ── Summary statistics ────────────────────────────────
    predicted_classes = [r["predicted_class"] for r in results]
    unique, counts = np.unique(predicted_classes, return_counts=True)
    print(f"\n  Unique classes predicted: {len(unique)}")
    print(f"  Most frequent: class {unique[np.argmax(counts)]} ({counts.max()} traces)")
    mean_conf = np.mean([r["confidence"] for r in results])
    print(f"  Mean confidence: {mean_conf:.4f}")

    # ── Save results ──────────────────────────────────────
    if args.output:
        output_data = {
            "num_traces": len(results),
            "predictions": [
                {
                    "filename": fname,
                    "predicted_class": res["predicted_class"],
                    "predicted_label": label_map.get(res["predicted_class"], "unknown") if label_map else None,
                    "confidence": res["confidence"],
                    **({"top_k": res["top_k"]} if "top_k" in res else {}),
                }
                for fname, res in zip(filenames, results)
            ],
        }
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\n[*] Predictions saved → {args.output}")

    print("\n[*] Done.")


if __name__ == "__main__":
    main()
