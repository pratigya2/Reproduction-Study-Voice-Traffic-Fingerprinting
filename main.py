"""
main.py — Entry point for reproducing the paper's experiments.

Usage:
  # Run all models on closed-world (both traffic):
  python main.py --closed_world_dir data/amazon_alexa/closed_world/gamma_100/gamma --traffic both --model all

  # Run a specific model on incoming-only traffic:
  python main.py --closed_world_dir data/amazon_alexa/closed_world/gamma_100/gamma --traffic incoming --model cnn

  # Open-world setting (uses open_world_dir as unmonitored):
  python main.py --closed_world_dir data/amazon_alexa/closed_world/gamma_100/gamma \
                 --open_world_dir data/amazon_alexa/open_world/open_world \
                 --open_world --model cnn

  # Run with synthetic data (for testing pipeline):
  python main.py --synthetic --model all

  # Run ensemble:
  python main.py --closed_world_dir data/amazon_alexa/closed_world/gamma_100/gamma --traffic both --model ensemble

  # Defense evaluation (Table 7):
  python main.py --closed_world_dir data/amazon_alexa/closed_world/gamma_100/gamma --defense --epsilon 0.005 --model cnn

  # Google Home dataset:
  python main.py --closed_world_dir data/google_home/closed_world/gamma_100/gamma --dataset google_home --traffic both --model all
"""

import argparse
import os
import sys
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── GPU memory management ─────────────────────────────────
# Enable memory growth so TF doesn't pre-allocate the entire GPU.
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU config error: {e}")

from config import (
    CNN_CONFIG_BOTH, LSTM_CONFIG_BOTH, SAE_CONFIG_BOTH,
    CNN_CONFIG_INCOMING, LSTM_CONFIG_INCOMING, SAE_CONFIG_INCOMING,
    GH_CNN_CONFIG_BOTH, GH_LSTM_CONFIG_BOTH, GH_SAE_CONFIG_BOTH,
    GH_CNN_CONFIG_INCOMING, GH_LSTM_CONFIG_INCOMING, GH_SAE_CONFIG_INCOMING,
    ENSEMBLE_WEIGHTS, NUM_FOLDS, RANDOM_SEED,
    DEFENSE_EPSILONS, DEFENSE_SENSITIVITY,
)
from utils.data_utils import (
    load_dataset, traces_to_numeric, traces_to_binary,
    normalize_features, generate_synthetic_dataset,
)
from trainer import (
    run_cross_validation, run_ensemble_evaluation,
    print_classification_report, print_open_world_report,
)


def get_configs(traffic_mode, dataset="amazon_echo"):
    """Return the correct hyperparameter configs based on traffic mode and dataset."""
    if dataset == "google_home":
        if traffic_mode == "incoming":
            return {
                "cnn": GH_CNN_CONFIG_INCOMING,
                "lstm": GH_LSTM_CONFIG_INCOMING,
                "sae": GH_SAE_CONFIG_INCOMING,
            }
        else:
            return {
                "cnn": GH_CNN_CONFIG_BOTH,
                "lstm": GH_LSTM_CONFIG_BOTH,
                "sae": GH_SAE_CONFIG_BOTH,
            }
    else:
        if traffic_mode == "incoming":
            return {
                "cnn": CNN_CONFIG_INCOMING,
                "lstm": LSTM_CONFIG_INCOMING,
                "sae": SAE_CONFIG_INCOMING,
            }
        else:
            return {
                "cnn": CNN_CONFIG_BOTH,
                "lstm": LSTM_CONFIG_BOTH,
                "sae": SAE_CONFIG_BOTH,
            }


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce: Fingerprinting Encrypted Voice Traffic "
                    "on Smart Speakers with Deep Learning (WiSec 2020)"
    )
    parser.add_argument("--closed_world_dir", type=str,
                        default="data/amazon_alexa/closed_world/gamma_100/gamma",
                        help="Path to closed-world class folders (e.g., data/amazon_alexa/closed_world/gamma_100/gamma)")
    parser.add_argument("--open_world_dir", type=str,
                        default="data/amazon_alexa/open_world/open_world",
                        help="Path to open-world class folders (used when --open_world is set)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data for testing the pipeline")
    parser.add_argument("--traffic", type=str, default="both",
                        choices=["both", "incoming"],
                        help="Traffic mode: 'both' or 'incoming'")
    parser.add_argument("--format", type=str, default="numeric",
                        choices=["numeric", "binary"],
                        help="Input format: 'numeric' or 'binary'")
    parser.add_argument("--model", type=str, default="all",
                        choices=["cnn", "lstm", "sae", "ensemble", "all"],
                        help="Which model(s) to train")
    parser.add_argument("--open_world", action="store_true",
                        help="Run open-world binary classification (always uses incoming traffic)")
    parser.add_argument("--monitored_per_class", type=int, default=200,
                        help="Max traces per monitored class in open-world (paper uses 200)")
    parser.add_argument("--num_classes", type=int, default=100,
                        help="Total number of voice command classes")
    parser.add_argument("--traces_per_class", type=int, default=200,
                        help="Number of traces per class (for synthetic data)")
    parser.add_argument("--dataset", type=str, default="amazon_echo",
                        choices=["amazon_echo", "google_home"],
                        help="Which dataset's hyperparameters to use")
    parser.add_argument("--defense", action="store_true",
                        help="Run defense evaluation (Table 7)")
    parser.add_argument("--epsilon", type=float, default=0.005,
                        help="d*-privacy epsilon for defense (smaller=more noise)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save results and training histories "
                             "(e.g., results/ae_both_numeric). Auto-generated if not set.")
    parser.add_argument("--resume_fold", type=int, default=0,
                        help="Resume CV from this fold (1-based). Folds before this "
                             "are loaded from saved models. E.g., --resume_fold 2 "
                             "skips fold 1 and starts training from fold 2.")
    args = parser.parse_args()

    # Auto-generate save_dir if not specified
    if args.save_dir is None and not args.synthetic:
        ds_tag = "gh" if args.dataset == "google_home" else "ae"
        traffic_tag = args.traffic
        fmt_tag = args.format
        if args.defense:
            save_tag = f"{ds_tag}_{traffic_tag}_{fmt_tag}_defense_eps{args.epsilon}"
        elif args.open_world:
            save_tag = f"{ds_tag}_openworld_{fmt_tag}"
        else:
            save_tag = f"{ds_tag}_{traffic_tag}_{fmt_tag}"
        args.save_dir = os.path.join("results", save_tag)
    elif args.synthetic:
        args.save_dir = os.path.join("results", "synthetic")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        print(f"[*] Results will be saved to: {args.save_dir}")

    configs = get_configs(args.traffic, args.dataset)

    # ── Load data ──────────────────────────────────────────
    if args.synthetic:
        print("\n[*] Using SYNTHETIC data for pipeline testing")
        traces, labels = generate_synthetic_dataset(
            num_classes=args.num_classes,
            traces_per_class=min(args.traces_per_class, 200),  # smaller for speed
            max_len=configs["cnn"]["input_dim"],
            seed=RANDOM_SEED,
        )
    elif args.open_world:
        # Open-world uses INCOMING traffic only (paper Section 6.3).
        # Monitored = closed-world classes (capped at monitored_per_class traces each).
        # Unmonitored = open-world classes (all valid traces).
        ow_traffic = "incoming"
        print(f"\n[*] Open-world setup  (traffic=incoming, as per paper Section 6.3)")
        print(f"    Monitored (closed-world): {args.closed_world_dir}")
        print(f"    Unmonitored (open-world): {args.open_world_dir}")

        cw_traces, cw_labels = load_dataset(args.closed_world_dir, traffic_mode=ow_traffic)
        ow_traces, _ = load_dataset(args.open_world_dir, traffic_mode=ow_traffic)

        # Limit monitored to args.monitored_per_class traces per class
        rng = np.random.RandomState(RANDOM_SEED)
        class_buckets: dict = {}
        for tr, lb in zip(cw_traces, cw_labels):
            class_buckets.setdefault(int(lb), []).append(tr)
        cw_traces_limited, cw_labels_limited = [], []
        for cls, trs in sorted(class_buckets.items()):
            rng.shuffle(trs)
            selected = trs[: args.monitored_per_class]
            cw_traces_limited.extend(selected)
            cw_labels_limited.extend([cls] * len(selected))

        # Binary labels: 1 = monitored, 0 = unmonitored
        traces = cw_traces_limited + ow_traces
        labels = np.array([1] * len(cw_traces_limited) + [0] * len(ow_traces))
        print(f"    Monitored traces: {len(cw_traces_limited)} | Unmonitored traces: {len(ow_traces)}")

        # Override traffic for config selection
        args.traffic = ow_traffic
    else:
        print(f"\n[*] Loading closed-world dataset from: {args.closed_world_dir}")
        print(f"    Traffic mode: {args.traffic}")
        traces, labels = load_dataset(args.closed_world_dir, traffic_mode=args.traffic)
        print(f"    Loaded {len(traces)} traces across {len(set(labels))} classes")

    # ── Auto-detect num_classes from actual data ───────────────────
    actual_num_classes = len(set(labels)) if not args.open_world else 2
    for cfg in configs.values():
        cfg["num_classes"] = actual_num_classes
    if actual_num_classes != args.num_classes:
        print(f"    [!] Auto-detected {actual_num_classes} classes (config default was {args.num_classes})")

    # ── Determine normalization method ─────────────────────────
    # Original code: numeric format uses preprocessing.scale() (StandardScaler)
    # Binary format is NOT normalized in the original code.
    if args.format == "numeric":
        norm_method = "standard"
    else:
        norm_method = None

    # ── Defense evaluation (Table 7) ───────────────────────────
    if args.defense and not args.synthetic:
        from defense.defense_pipeline import generate_obfuscated_dataset

        print(f"\n[*] DEFENSE EVALUATION (epsilon={args.epsilon})")
        print(f"    This reproduces Table 7 from the paper.\n")

        obf_traces, obf_labels, stats = generate_obfuscated_dataset(
            args.closed_world_dir,
            epsilon=args.epsilon,
            traffic_mode=args.traffic,
            sensitivity=DEFENSE_SENSITIVITY,
        )
        print(f"    Defense stats: {stats}")

        # Train on obfuscated, test on obfuscated (adaptive attacker — Case 2)
        models_to_run = ["cnn", "lstm", "sae"] if args.model == "all" else [args.model]
        if args.model == "ensemble":
            models_to_run = ["cnn", "lstm", "sae"]

        defense_results = {}
        for model_type in models_to_run:
            if model_type == "ensemble":
                continue
            cfg = configs[model_type]
            input_dim = cfg["input_dim"]

            if args.format == "numeric":
                X_obf = traces_to_numeric(obf_traces, input_dim)
            else:
                X_obf = traces_to_binary(obf_traces, input_dim)
            if norm_method is not None:
                X_obf = normalize_features(X_obf, method=norm_method)

            print(f"\n[*] Defense — {model_type.upper()} (train obfuscated, test obfuscated)")
            accs, y_true, y_pred = run_cross_validation(
                model_type, cfg, X_obf, obf_labels,
                n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
                save_dir=args.save_dir,
            )
            mean_acc = np.mean(accs)
            defense_results[model_type] = mean_acc
            print(f"    {model_type.upper()} defense accuracy: {mean_acc:.4f}")

        print(f"\n{'='*60}")
        print(f"  DEFENSE RESULTS (epsilon={args.epsilon})")
        print(f"{'='*60}")
        for mt, acc in defense_results.items():
            print(f"  {mt.upper()}: {acc:.2%}")
        print("\n[*] Done (defense).")
        return

    # ── Convert to feature matrix ──────────────────────────
    # Use the max input_dim across models for a common representation.
    # Each model will get data truncated/padded to its own input_dim.
    if args.format == "numeric":
        print("[*] Using NUMERIC format (StandardScaler normalization)")
    else:
        print("[*] Using BINARY format (no normalization)")

    # For open-world, re-fetch configs with the (possibly overridden) traffic mode.
    if args.open_world:
        configs = get_configs(args.traffic)  # re-fetch after possible traffic override
        for cfg in configs.values():
            cfg["num_classes"] = 2

    # ── Run models ─────────────────────────────────────────

    if args.model == "ensemble":
        # Ensemble needs all three models with potentially different input dims.
        # Build X with the maximum input_dim across all three models so each
        # can truncate to its own dim inside run_ensemble_evaluation.
        max_dim = max(cfg["input_dim"] for cfg in configs.values())
        if args.format == "numeric":
            X_all = traces_to_numeric(traces, max_dim)
        else:
            X_all = traces_to_binary(traces, max_dim)
        if norm_method is not None:
            X_all = normalize_features(X_all, method=norm_method)

        print("\n[*] Running ENSEMBLE with 5-fold CV...")
        results = run_ensemble_evaluation(
            configs, X_all, labels,  # pass full X; truncation per model happens inside
            n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
            ensemble_weights=list(ENSEMBLE_WEIGHTS.values()),
            save_dir=args.save_dir,
        )

    elif args.model == "all":
        # Run each model independently
        for model_type in ["cnn", "lstm", "sae"]:
            cfg = configs[model_type]
            input_dim = cfg["input_dim"]

            if args.format == "numeric":
                X = traces_to_numeric(traces, input_dim)
            else:
                X = traces_to_binary(traces, input_dim)
            if norm_method is not None:
                X = normalize_features(X, method=norm_method)
            y = labels

            print(f"\n[*] Running {model_type.upper()} with 5-fold CV...")
            print(f"    Input dim: {input_dim} | Classes: {cfg['num_classes']}")
            print(f"    Samples: {len(y)}")

            accs, y_true, y_pred = run_cross_validation(
                model_type, cfg, X, y,
                n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
                save_dir=args.save_dir,
                resume_fold=args.resume_fold,
            )
            if args.open_world:
                print_open_world_report(y_true, y_pred, fold_accuracies=accs)
            else:
                print_classification_report(y_true, y_pred, cfg["num_classes"])

    else:
        # Single model
        model_type = args.model
        cfg = configs[model_type]
        input_dim = cfg["input_dim"]

        if args.format == "numeric":
            X = traces_to_numeric(traces, input_dim)
        else:
            X = traces_to_binary(traces, input_dim)
        if norm_method is not None:
            X = normalize_features(X, method=norm_method)
        y = labels

        print(f"\n[*] Running {model_type.upper()} with 5-fold CV...")
        print(f"    Input dim: {input_dim} | Classes: {cfg['num_classes']}")
        print(f"    Samples: {len(y)}")

        accs, y_true, y_pred = run_cross_validation(
            model_type, cfg, X, y,
            n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
            save_dir=args.save_dir,
            resume_fold=args.resume_fold,
        )
        if args.open_world:
            print_open_world_report(y_true, y_pred, fold_accuracies=accs)
        else:
            print_classification_report(y_true, y_pred, cfg["num_classes"])

    print("\n[*] Done.")


if __name__ == "__main__":
    main()
