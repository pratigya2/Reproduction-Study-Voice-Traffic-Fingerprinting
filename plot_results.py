#!/usr/bin/env python3
"""
plot_results.py — Generate ALL paper figures from saved training histories & results.

Reproduces:
  - Training loss & accuracy curves (per model, per fold)
  - Table 2/3/4: Accuracy comparison bar charts
  - Figure 4: Heatmaps of traffic traces
  - Figure 5: Data size impact on accuracy
  - Figure 6: Open-world ROC curves (if open-world results exist)
  - Figure 7/8: Defense accuracy vs. epsilon
  - Confusion matrices

Usage:
  # Plot loss/accuracy curves from a specific experiment:
  python plot_results.py --plot training_curves --results_dir results/ae_both_numeric

  # Plot all available results:
  python plot_results.py --plot all

  # Generate comparison tables:
  python plot_results.py --plot tables

  # Plot only heatmaps:
  python plot_results.py --plot heatmaps --data_dir data/amazon_alexa/closed_world/gamma_100/gamma
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ── Constants ─────────────────────────────────────────────────────

PAPER_TARGETS = {
    "ae_both_numeric": {
        "cnn": 89.05, "lstm": 88.65, "sae": 75.98,
        "averaging_ensemble": 90.48, "weighted_ensemble": 92.89,
        "label": "Amazon Echo — Both Traffic (Table 2)",
    },
    "ae_incoming_numeric": {
        "cnn": 81.69, "lstm": 85.09, "sae": 73.77,
        "averaging_ensemble": 84.78, "weighted_ensemble": 86.37,
        "label": "Amazon Echo — Incoming Only (Table 4)",
    },
    "gh_both_numeric": {
        "cnn": 99.22, "lstm": 98.62, "sae": 92.34,
        "label": "Google Home — Both Traffic (Table 3)",
    },
    "gh_incoming_numeric": {
        "cnn": 88.50, "lstm": 92.24, "sae": 81.57,
        "label": "Google Home — Incoming Only",
    },
    "ae_both_binary": {
        "cnn": 84.92, "lstm": 86.51, "sae": 69.00,
        "label": "Amazon Echo — Both Traffic, Binary (Table 2)",
    },
    "ae_incoming_binary": {
        "cnn": 75.42, "lstm": 78.46, "sae": 68.78,
        "label": "Amazon Echo — Incoming Only, Binary (Table 4)",
    },
}

MODEL_COLORS = {
    "cnn": "#2196F3",
    "lstm": "#4CAF50",
    "sae": "#FF9800",
    "averaging_ensemble": "#9C27B0",
    "weighted_ensemble": "#F44336",
}

PLOT_STYLE = {
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
}
plt.rcParams.update(PLOT_STYLE)


# ── 1. Training Curves (Loss & Accuracy) ─────────────────────────

def plot_training_curves(results_dir, output_dir=None):
    """
    Plot training loss and accuracy curves from saved history JSON files.
    
    Generates:
      - Per-model: overlay of all 5 folds
      - Combined: all models on one plot (mean across folds)
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    hist_dir = os.path.join(results_dir, "histories")
    if not os.path.isdir(hist_dir):
        print(f"  [!] No histories directory found at {hist_dir}")
        return

    # Discover model types from history files
    hist_files = sorted(glob.glob(os.path.join(hist_dir, "*_clf.json")))
    if not hist_files:
        print(f"  [!] No training history files found in {hist_dir}")
        return

    # Group by model type
    model_histories = {}
    for fpath in hist_files:
        fname = os.path.basename(fpath)
        parts = fname.replace("_clf.json", "").rsplit("_fold", 1)
        model_type = parts[0]
        fold = int(parts[1]) if len(parts) > 1 else 1
        if model_type not in model_histories:
            model_histories[model_type] = {}
        with open(fpath, "r") as f:
            model_histories[model_type][fold] = json.load(f)

    # Also discover SAE autoencoder histories
    ae_hist_files = sorted(glob.glob(os.path.join(hist_dir, "*_ae.json")))
    ae_histories = {}
    for fpath in ae_hist_files:
        fname = os.path.basename(fpath)
        parts = fname.replace("_ae.json", "").rsplit("_fold", 1)
        fold = int(parts[1]) if len(parts) > 1 else 1
        ae_histories[fold] = json.load(fpath) if False else None
        with open(fpath, "r") as f:
            ae_histories[fold] = json.load(f)

    exp_name = os.path.basename(results_dir)

    # ── Per-model: all folds overlaid ──
    for model_type, folds in model_histories.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{model_type.upper()} — Training Curves ({exp_name})", fontsize=14)

        for fold_num, hist in sorted(folds.items()):
            epochs = range(1, len(hist.get("loss", [])) + 1)

            # Loss
            axes[0].plot(epochs, hist.get("loss", []),
                        alpha=0.6, label=f"Fold {fold_num} train")
            if "val_loss" in hist:
                axes[0].plot(epochs, hist["val_loss"],
                            linestyle="--", alpha=0.6, label=f"Fold {fold_num} val")

            # Accuracy
            acc_key = "accuracy" if "accuracy" in hist else "acc"
            val_acc_key = "val_accuracy" if "val_accuracy" in hist else "val_acc"
            if acc_key in hist:
                axes[1].plot(epochs, hist[acc_key],
                            alpha=0.6, label=f"Fold {fold_num} train")
            if val_acc_key in hist:
                axes[1].plot(epochs, hist[val_acc_key],
                            linestyle="--", alpha=0.6, label=f"Fold {fold_num} val")

        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training & Validation Loss")
        axes[0].legend(fontsize=8, ncol=2)
        axes[0].grid(True, alpha=0.3)

        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Training & Validation Accuracy")
        axes[1].legend(fontsize=8, ncol=2)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(output_dir, f"{model_type}_training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot] {path}")

    # ── SAE autoencoder pre-training curves ──
    if ae_histories:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        fig.suptitle(f"SAE Autoencoder Pre-training ({exp_name})", fontsize=14)
        for fold_num, hist in sorted(ae_histories.items()):
            if hist is None:
                continue
            epochs = range(1, len(hist.get("loss", [])) + 1)
            ax.plot(epochs, hist.get("loss", []),
                    alpha=0.6, label=f"Fold {fold_num} train")
            if "val_loss" in hist:
                ax.plot(epochs, hist["val_loss"],
                        linestyle="--", alpha=0.6, label=f"Fold {fold_num} val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction Loss (MSE)")
        ax.set_title("SAE Autoencoder Pre-training Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(output_dir, "sae_autoencoder_loss.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot] {path}")

    # ── Combined: mean across folds ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"All Models — Mean Training Curves ({exp_name})", fontsize=14)

    for model_type, folds in model_histories.items():
        color = MODEL_COLORS.get(model_type, None)

        # Compute mean across folds (pad to max length)
        all_losses, all_val_losses = [], []
        all_accs, all_val_accs = [], []

        for fold_num, hist in folds.items():
            all_losses.append(hist.get("loss", []))
            all_val_losses.append(hist.get("val_loss", []))
            acc_key = "accuracy" if "accuracy" in hist else "acc"
            val_acc_key = "val_accuracy" if "val_accuracy" in hist else "val_acc"
            all_accs.append(hist.get(acc_key, []))
            all_val_accs.append(hist.get(val_acc_key, []))

        def _mean_curves(curves):
            if not curves or not any(curves):
                return []
            max_len = max(len(c) for c in curves)
            padded = []
            for c in curves:
                if c:
                    padded.append(c + [c[-1]] * (max_len - len(c)))
            return np.mean(padded, axis=0).tolist() if padded else []

        mean_loss = _mean_curves(all_losses)
        mean_val_loss = _mean_curves(all_val_losses)
        mean_acc = _mean_curves(all_accs)
        mean_val_acc = _mean_curves(all_val_accs)

        epochs = range(1, len(mean_loss) + 1)
        if mean_loss:
            axes[0].plot(epochs, mean_loss, color=color,
                        label=f"{model_type.upper()} train")
        if mean_val_loss:
            axes[0].plot(epochs, mean_val_loss, color=color,
                        linestyle="--", label=f"{model_type.upper()} val")
        epochs_acc = range(1, len(mean_acc) + 1)
        if mean_acc:
            axes[1].plot(epochs_acc, mean_acc, color=color,
                        label=f"{model_type.upper()} train")
        if mean_val_acc:
            axes[1].plot(epochs_acc, mean_val_acc, color=color,
                        linestyle="--", label=f"{model_type.upper()} val")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Mean Loss (across folds)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Mean Accuracy (across folds)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "combined_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] {path}")


# ── 2. Accuracy Comparison Bar Charts (Tables 2, 3, 4) ───────────

def plot_accuracy_tables(results_base="results", output_dir=None):
    """
    Generate bar charts comparing our results vs. paper targets.
    Looks for *_results.json and ensemble_results.json in each experiment folder.
    """
    if output_dir is None:
        output_dir = os.path.join(results_base, "plots")
    os.makedirs(output_dir, exist_ok=True)

    experiments = {}
    for exp_name in sorted(os.listdir(results_base)):
        exp_path = os.path.join(results_base, exp_name)
        if not os.path.isdir(exp_path) or exp_name in ("plots", "synthetic"):
            continue
        exp_results = {}
        for jf in glob.glob(os.path.join(exp_path, "*_results.json")):
            with open(jf) as f:
                data = json.load(f)
            model_name = os.path.basename(jf).replace("_results.json", "")
            if model_name == "ensemble":
                # Ensemble file has nested structure
                for key, val in data.items():
                    exp_results[key] = val["mean_accuracy"] * 100
            else:
                exp_results[model_name] = data["mean_accuracy"] * 100
        if exp_results:
            experiments[exp_name] = exp_results

    if not experiments:
        print("  [!] No experiment results found to plot tables.")
        return

    # Create one bar chart per experiment
    for exp_name, our_results in experiments.items():
        targets = PAPER_TARGETS.get(exp_name, {})
        label = targets.get("label", exp_name)

        models = sorted(our_results.keys())
        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 5))

        our_vals = [our_results[m] for m in models]
        bars1 = ax.bar(x - width/2, our_vals, width, label="Our Result",
                       color="#2196F3", alpha=0.8)

        if targets:
            target_vals = [targets.get(m, 0) for m in models]
            bars2 = ax.bar(x + width/2, target_vals, width, label="Paper Target",
                          color="#FF9800", alpha=0.8)

        ax.set_ylabel("Accuracy (%)")
        ax.set_title(label)
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in models], rotation=15)
        ax.legend()
        ax.grid(True, alpha=0.2, axis="y")
        ax.set_ylim(0, 105)

        # Add value labels on bars
        for bar in bars1:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
        if targets:
            for bar in bars2:
                h = bar.get_height()
                if h > 0:
                    ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                               xytext=(0, 3), textcoords="offset points",
                               ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        path = os.path.join(output_dir, f"{exp_name}_accuracy_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot] {path}")

    # ── Combined summary table ──
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis("off")

    # Build table data
    all_models = ["cnn", "lstm", "sae", "weighted_ensemble"]
    headers = ["Experiment"] + [m.upper() for m in all_models]
    table_data = []

    for exp_name, our_results in sorted(experiments.items()):
        targets = PAPER_TARGETS.get(exp_name, {})
        row = [targets.get("label", exp_name)]
        for m in all_models:
            ours = our_results.get(m, None)
            target = targets.get(m, None)
            if ours is not None and target is not None:
                row.append(f"{ours:.1f}%\n(target: {target:.1f}%)")
            elif ours is not None:
                row.append(f"{ours:.1f}%")
            else:
                row.append("—")
        table_data.append(row)

    if table_data:
        table = ax.table(cellText=table_data, colLabels=headers,
                        loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 2.0)
        # Color header
        for j in range(len(headers)):
            table[0, j].set_facecolor("#E3F2FD")
            table[0, j].set_text_props(weight="bold")

        plt.title("Results Summary — All Experiments", fontsize=14, pad=20)
        path = os.path.join(output_dir, "results_summary_table.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot] {path}")


# ── 3. Figure 4: Traffic Trace Heatmaps ──────────────────────────

def plot_heatmaps(data_dir, output_dir="results/plots",
                  commands=None, n_traces=10):
    """
    Reproduce Figure 4: heatmap of traffic traces for specific commands.
    Red = outgoing traffic, Blue = incoming traffic.
    """
    os.makedirs(output_dir, exist_ok=True)

    if commands is None:
        # Paper uses these 4 time-sensitive commands
        commands = [
            "What is my sports update?",
            "What is the date tomorrow?",
            "What is my traffic report?",
            "What is the price of bitcoin?",
        ]

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from defense.defense_pipeline import load_raw_dataset

    raw_traces, label_strs, _ = load_raw_dataset(data_dir)

    fig, axes = plt.subplots(len(commands), 1,
                             figsize=(14, 3.5 * len(commands)))
    if len(commands) == 1:
        axes = [axes]

    for ax, cmd in zip(axes, commands):
        cmd_norm = cmd.replace(" ", "_").rstrip("?").lower()
        matching = []
        for trace, label in zip(raw_traces, label_strs):
            label_norm = label.replace(" ", "_").rstrip("?").lower()
            if label_norm == cmd_norm or label_norm.startswith(cmd_norm[:20]):
                matching.append(trace)
            if len(matching) >= n_traces:
                break

        if not matching:
            ax.set_title(f'"{cmd}" (no traces found)', fontsize=10)
            ax.axis("off")
            continue

        max_len = max(len(t) for t in matching[:n_traces])
        heatmap = np.zeros((min(n_traces, len(matching)), min(max_len, 500)))

        for i, trace in enumerate(matching[:n_traces]):
            for j in range(min(len(trace), 500)):
                t, sz, d = trace[j]
                heatmap[i, j] = sz * d

        vmax = max(abs(heatmap.min()), abs(heatmap.max())) or 1
        im = ax.imshow(heatmap, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(f'"{cmd}"', fontsize=10)
        ax.set_ylabel("Trace #")
        ax.set_xlabel("Packet index")
        plt.colorbar(im, ax=ax, shrink=0.8, label="Signed packet size")

    plt.suptitle("Figure 4: Traffic Trace Heatmaps\n(Red=outgoing, Blue=incoming)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "figure4_heatmaps.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] {path}")


# ── 4. Figure 5: Data Size Impact ────────────────────────────────

def plot_data_size_impact(results_dir="results", output_dir=None):
    """
    Plot Figure 5 from saved data_size_impact.json (produced by analysis.py).
    Or generate from raw accuracy data if available.
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(results_dir, "figure5_data_size.json")
    if not os.path.exists(json_path):
        print(f"  [!] {json_path} not found. Run the data_size experiment first.")
        print(f"      python analysis.py --analysis figure5 --data_dir <path>")
        return

    with open(json_path) as f:
        data = json.load(f)

    sizes = data["sizes"]
    fig, ax = plt.subplots(figsize=(10, 6))

    for model_type in ["cnn", "lstm", "sae"]:
        if model_type in data:
            accs = data[model_type]
            color = MODEL_COLORS.get(model_type, None)
            ax.plot(sizes, [a * 100 for a in accs], marker="o",
                    color=color, linewidth=2, markersize=6,
                    label=model_type.upper())

    ax.set_xlabel("Number of Traffic Traces per Class", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Figure 5: Impact of Data Size on Attack Accuracy", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(sizes) - 50, max(sizes) + 50)

    plt.tight_layout()
    path = os.path.join(output_dir, "figure5_data_size_impact.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] {path}")


# ── 5. Open-World ROC Curves (Figure 6) ──────────────────────────

def plot_open_world_roc(results_dir="results", output_dir=None):
    """
    Plot ROC curves from open-world results (if available).
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    ow_dir = os.path.join(results_dir, "ae_openworld_numeric")
    if not os.path.isdir(ow_dir):
        print("  [!] No open-world results found. Skipping ROC plot.")
        return

    json_path = os.path.join(ow_dir, "open_world_roc.json")
    if not os.path.exists(json_path):
        print(f"  [!] {json_path} not found.")
        return

    with open(json_path) as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 6))
    for model_type in ["cnn", "lstm", "sae"]:
        if model_type in data:
            fpr = data[model_type]["fpr"]
            tpr = data[model_type]["tpr"]
            auc = data[model_type].get("auc", 0)
            color = MODEL_COLORS.get(model_type, None)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{model_type.upper()} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Figure 6: Open-World ROC Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "figure6_open_world_roc.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] {path}")


# ── 6. Defense Accuracy vs Epsilon (Figure 7/8) ──────────────────

def plot_defense_results(results_dir="results", output_dir=None):
    """
    Plot defense accuracy vs. epsilon from saved results.
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    # Look for defense results
    defense_dirs = sorted(glob.glob(os.path.join(results_dir, "*defense*")))
    if not defense_dirs:
        print("  [!] No defense results found. Skipping defense plot.")
        return

    # Collect results per epsilon
    model_eps_acc = {}  # model → {eps: acc}
    for dd in defense_dirs:
        for jf in glob.glob(os.path.join(dd, "*_results.json")):
            with open(jf) as f:
                data = json.load(f)
            model = data.get("model", os.path.basename(jf).replace("_results.json", ""))
            acc = data.get("mean_accuracy", 0)
            # Extract epsilon from dir name
            dname = os.path.basename(dd)
            try:
                eps = float(dname.split("eps")[1])
            except (IndexError, ValueError):
                continue
            if model not in model_eps_acc:
                model_eps_acc[model] = {}
            model_eps_acc[model][eps] = acc * 100

    if not model_eps_acc:
        print("  [!] Could not parse defense results.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_type in ["cnn", "lstm", "sae"]:
        if model_type in model_eps_acc:
            eps_acc = model_eps_acc[model_type]
            epsilons = sorted(eps_acc.keys())
            accs = [eps_acc[e] for e in epsilons]
            color = MODEL_COLORS.get(model_type, None)
            ax.plot(epsilons, accs, marker="o", color=color,
                    linewidth=2, label=model_type.upper())

    ax.set_xlabel("Privacy Parameter ε", fontsize=12)
    ax.set_xscale("log")
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Figure 7: Defense — Accuracy vs. Privacy Parameter ε", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "figure7_defense_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] {path}")


# ── 7. Confusion Matrices ────────────────────────────────────────

def plot_confusion_matrix_from_results(results_dir, output_dir=None):
    """
    If prediction data is saved, generate confusion matrices.
    (This requires y_true/y_pred arrays — add to save if needed.)
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)
    print("  [!] Confusion matrix plotting requires saved predictions. Skipping.")


# ── 8. Per-Category Analysis (Table 5) ───────────────────────────

def plot_per_category(results_dir="results", output_dir=None):
    """
    Plot per-category accuracy comparison from Table 5 results.
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(results_dir, "table5_per_category.json")
    if not os.path.exists(json_path):
        print(f"  [!] {json_path} not found. Run: python analysis.py --analysis table5")
        return

    with open(json_path) as f:
        data = json.load(f)

    categories = list(data.keys())
    models = ["cnn", "lstm", "sae"]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        accs = [data[cat].get(model, 0) * 100 for cat in categories]
        color = MODEL_COLORS.get(model, None)
        bars = ax.bar(x + i * width, accs, width, label=model.upper(),
                     color=color, alpha=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    ax.set_xlabel("Voice Command Category")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Table 5: Per-Category Attack Accuracy")
    ax.set_xticks(x + width)
    ax.set_xticklabels([c.replace("_", " ").title() for c in categories])
    ax.legend()
    ax.grid(True, alpha=0.2, axis="y")
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(output_dir, "table5_per_category.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] {path}")


# ── Master "plot all" function ────────────────────────────────────

def plot_all(results_dir="results", data_dir=None):
    """Generate all available plots from saved results."""
    output_dir = os.path.join(results_dir, "plots")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Generating all plots from: {results_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*60}\n")

    # 1. Training curves for each experiment
    for exp_name in sorted(os.listdir(results_dir)):
        exp_path = os.path.join(results_dir, exp_name)
        hist_path = os.path.join(exp_path, "histories")
        if os.path.isdir(hist_path):
            print(f"\n[Training Curves] {exp_name}")
            exp_output = os.path.join(output_dir, exp_name)
            plot_training_curves(exp_path, output_dir=exp_output)

    # 2. Accuracy comparison tables
    print(f"\n[Accuracy Tables]")
    plot_accuracy_tables(results_dir, output_dir)

    # 3. Heatmaps
    if data_dir:
        print(f"\n[Figure 4: Heatmaps]")
        plot_heatmaps(data_dir, output_dir)

    # 4. Data size impact
    print(f"\n[Figure 5: Data Size Impact]")
    plot_data_size_impact(results_dir, output_dir)

    # 5. Open-world ROC
    print(f"\n[Figure 6: Open-World ROC]")
    plot_open_world_roc(results_dir, output_dir)

    # 6. Defense
    print(f"\n[Figure 7: Defense]")
    plot_defense_results(results_dir, output_dir)

    # 7. Per-category
    print(f"\n[Table 5: Per-Category]")
    plot_per_category(results_dir, output_dir)

    print(f"\n{'='*60}")
    print(f"  All plots generated in: {output_dir}")
    print(f"{'='*60}")


# ── CLI ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate paper figures from saved training results."
    )
    parser.add_argument("--plot", type=str, default="all",
                        choices=["all", "training_curves", "tables",
                                 "heatmaps", "data_size", "roc",
                                 "defense", "per_category"],
                        help="Which plot(s) to generate")
    parser.add_argument("--results_dir", type=str, default="results",
                        help="Base results directory")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Dataset directory (for heatmaps)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for plots")
    args = parser.parse_args()

    out = args.output_dir or os.path.join(args.results_dir, "plots")

    if args.plot == "all":
        plot_all(args.results_dir, args.data_dir)
    elif args.plot == "training_curves":
        plot_training_curves(args.results_dir, out)
    elif args.plot == "tables":
        plot_accuracy_tables(args.results_dir, out)
    elif args.plot == "heatmaps":
        if not args.data_dir:
            print("ERROR: --data_dir required for heatmaps")
            sys.exit(1)
        plot_heatmaps(args.data_dir, out)
    elif args.plot == "data_size":
        plot_data_size_impact(args.results_dir, out)
    elif args.plot == "roc":
        plot_open_world_roc(args.results_dir, out)
    elif args.plot == "defense":
        plot_defense_results(args.results_dir, out)
    elif args.plot == "per_category":
        plot_per_category(args.results_dir, out)
