"""
Analysis scripts for reproducing specific paper figures and tables.

  - Table 5: Per-category attack accuracy (single/time-sensitive/multiple)
  - Figure 5: Impact of data size on attack accuracy
  - Figure 4: Heatmap visualization of traffic traces
  - Table 7: Defense evaluation
  - Table 8: Defense latency and bandwidth tradeoffs
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CNN_CONFIG_INCOMING, LSTM_CONFIG_INCOMING, SAE_CONFIG_INCOMING,
    CNN_CONFIG_BOTH, LSTM_CONFIG_BOTH, SAE_CONFIG_BOTH,
    ENSEMBLE_WEIGHTS, NUM_FOLDS, RANDOM_SEED,
)
from utils.data_utils import (
    load_dataset, traces_to_numeric, traces_to_binary,
    normalize_features, get_kfold_splits, prepare_data,
)
from trainer import run_cross_validation


# ── Voice command categories (Amazon Echo, Table 1 / Table 5) ────

# Categories from the paper (Section 5):
#   Single response: response is always the same
#   Time-sensitive: response changes over time
#   Multiple response: multiple possible responses
# We tag commands based on the paper's description.

SINGLE_RESPONSE_COMMANDS = {
    "How deep is the Indian Ocean?",
    "How do you spell appreciate?",
    "How far away is the moon?",
    "How hot is the sun?",
    "How many days are in September?",
    "How many days in a year?",
    "How many ounces in a pound?",
    "How many seconds are in a year?",
    "How many teaspoons are in a tablespoon?",
    "How much does an elephant weigh?",
    "How old are you?",
    "How old is Henry Winkler?",
    "How old is Serena Williams?",
    "How tall is Steph Curry?",
    "How tall is the Empire State Building?",
    "How tall is The Rock?",
    "Is a tomato a fruit or a vegetable?",
    "Translate good morning to Spanish",
    "What can you do?",
    "What is brief mode?",
    "What is gluten?",
    "What is Roblox?",
    "What is the capital of Spain?",
    "What is the fourth book in the Narnia series?",
    "What is the history of Labor Day?",
    "What is the longest word?",
    "What is zero divided by zero?",
    "When is Boxing Day?",
    "When is Hanukkah?",
    "Where did Yoda live?",
    "Where is Mount Rushmore?",
    "Do dogs dream?",
    "Do you like cats or dogs?",
    "Give me a dinosaur fact",
    "How many fantasy points does LeBron James have?",
    "How much is an ounce of gold?",
    "What is the AFC North Standings?",
    "What is your mission?",
    "Who is in Mastodon?",
    "Why do leaves change color in the fall?",
    "What is Homecoming about?",
    "Who is your favorite author?",
    "Who is your favorite poet?",
    "Who is your favorite superhero?",
    "What is your favorite flower?",
}

TIME_SENSITIVE_COMMANDS = {
    "How many days until Christmas?",
    "How many days until Thanksgiving?",
    "What is my sports update?",
    "What is my traffic report?",
    "What is the date tomorrow?",
    "What is the number one song this week?",
    "What is the price of bitcoin?",
    "What is the score of the Eagles game?",
    "What is the score of the Red Sox game?",
    "What is the time in Singapore?",
    "What is the weather for Sunday?",
    "What is the weather?",
    "What is trending?",
    "What movies are playing?",
    "What were yesterdays scores?",
    "When does daylight saving time end?",
    "Who is playing Monday Night Football?",
    "Who is second in the NBA Western Conference?",
    "Who is winning the World Series?",
    "Who scored for the Golden Knights?",
    "Will it rain tomorrow?",
}

# Multiple response = everything else (34% of 100 classes)
# We don't enumerate them — they're the complement.


def get_command_category(command_name):
    """Return category for a voice command name."""
    # Normalize for matching (strip punctuation differences)
    normalized = command_name.replace("_", " ").strip()
    for s in SINGLE_RESPONSE_COMMANDS:
        if normalized.lower().startswith(s.lower()[:20]):
            return "single"
    for s in TIME_SENSITIVE_COMMANDS:
        if normalized.lower().startswith(s.lower()[:20]):
            return "time_sensitive"
    return "multiple"


# ── Table 5: Per-category accuracy ───────────────────────────────

def run_per_category_analysis(data_dir, output_dir="results",
                              traffic_mode="incoming", fmt="numeric"):
    """
    Reproduce Table 5: Attack accuracy per command category.

    Separates the dataset into 3 sub-datasets by command category,
    then evaluates CNN, LSTM, SAE on each sub-dataset.
    """
    os.makedirs(output_dir, exist_ok=True)

    configs = {
        "cnn": CNN_CONFIG_INCOMING if traffic_mode == "incoming" else CNN_CONFIG_BOTH,
        "lstm": LSTM_CONFIG_INCOMING if traffic_mode == "incoming" else LSTM_CONFIG_BOTH,
        "sae": SAE_CONFIG_INCOMING if traffic_mode == "incoming" else SAE_CONFIG_BOTH,
    }

    print(f"\n{'='*70}")
    print(f"  TABLE 5: Per-Category Analysis ({traffic_mode} traffic, {fmt} format)")
    print(f"{'='*70}\n")

    traces, labels = load_dataset(data_dir, traffic_mode=traffic_mode)

    # We need to map labels back to command names to categorize them.
    # Re-do the label extraction to get command names.
    from utils.data_utils import load_dataset as _load
    # Get the unique label names
    import csv
    file_entries = []
    folders = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))],
        key=lambda x: int(x) if x.isdigit() else x,
    )
    for folder in folders:
        folder_path = os.path.join(data_dir, folder)
        for fname in sorted(f for f in os.listdir(folder_path) if f.endswith(".csv")):
            fpath = os.path.join(folder_path, fname)
            if os.path.isfile(fpath):
                question = fname.split("_??_")[0] if "_??_" in fname else fname
                file_entries.append(question)

    unique_questions = sorted(set(file_entries))
    label_to_name = {i: q for i, q in enumerate(unique_questions)}

    # Categorize classes
    category_classes = {"single": [], "time_sensitive": [], "multiple": []}
    for cls_id, name in label_to_name.items():
        cat = get_command_category(name)
        category_classes[cat].append(cls_id)

    print(f"  Single response: {len(category_classes['single'])} classes")
    print(f"  Time-sensitive:  {len(category_classes['time_sensitive'])} classes")
    print(f"  Multiple:        {len(category_classes['multiple'])} classes")

    results = {}
    for cat_name, class_ids in category_classes.items():
        if not class_ids:
            continue
        # Filter traces belonging to this category
        mask = np.isin(labels, class_ids)
        cat_traces = [t for t, m in zip(traces, mask) if m]
        cat_labels_orig = labels[mask]

        # Re-index labels to 0..N-1
        unique_cat = sorted(set(cat_labels_orig))
        remap = {old: new for new, old in enumerate(unique_cat)}
        cat_labels = np.array([remap[l] for l in cat_labels_orig])
        n_classes = len(unique_cat)

        print(f"\n  Category: {cat_name} ({n_classes} classes, {len(cat_traces)} traces)")

        cat_results = {}
        for model_type in ["cnn", "lstm", "sae"]:
            cfg = dict(configs[model_type])
            cfg["num_classes"] = n_classes
            input_dim = cfg["input_dim"]

            if fmt == "numeric":
                X = traces_to_numeric(cat_traces, input_dim)
            else:
                X = traces_to_binary(cat_traces, input_dim)
            if fmt == "numeric":
                X = normalize_features(X, method="standard")

            accs, _, _ = run_cross_validation(
                model_type, cfg, X, cat_labels,
                n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
            )
            mean_acc = np.mean(accs)
            cat_results[model_type] = mean_acc
            print(f"    {model_type.upper()}: {mean_acc:.2%}")

        results[cat_name] = cat_results

    # Print summary table
    print(f"\n{'='*70}")
    print(f"  TABLE 5 SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Category':<18} {'CNN':>8} {'LSTM':>8} {'SAE':>8}")
    print(f"  {'-'*42}")
    for cat_name in ["single", "time_sensitive", "multiple"]:
        if cat_name in results:
            r = results[cat_name]
            print(f"  {cat_name:<18} {r.get('cnn',0):>7.2%} {r.get('lstm',0):>7.2%} {r.get('sae',0):>7.2%}")

    # Save to JSON for plotting
    json_path = os.path.join(output_dir, "table5_per_category.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[*] Table 5 data saved to {json_path}")

    return results


# ── Figure 5: Data size impact ───────────────────────────────────

def run_data_size_impact(data_dir, output_dir="results",
                         traffic_mode="both", fmt="numeric",
                         sizes=None, models=None):
    """
    Reproduce Figure 5: accuracy vs. number of traces per class.

    Trains models with subsets of data (100 to 1300 per class, step 100).
    """
    os.makedirs(output_dir, exist_ok=True)

    if sizes is None:
        sizes = list(range(100, 1400, 100))
    if models is None:
        models = ["cnn", "lstm", "sae"]

    configs_all = {
        "cnn": CNN_CONFIG_BOTH if traffic_mode == "both" else CNN_CONFIG_INCOMING,
        "lstm": LSTM_CONFIG_BOTH if traffic_mode == "both" else LSTM_CONFIG_INCOMING,
        "sae": SAE_CONFIG_BOTH if traffic_mode == "both" else SAE_CONFIG_INCOMING,
    }

    print(f"\n{'='*70}")
    print(f"  FIGURE 5: Data Size Impact ({traffic_mode} traffic, {fmt} format)")
    print(f"{'='*70}\n")

    # Load full dataset
    all_traces, all_labels = load_dataset(data_dir, traffic_mode=traffic_mode)

    # Group by class
    rng = np.random.RandomState(RANDOM_SEED)
    class_buckets = {}
    for tr, lb in zip(all_traces, all_labels):
        class_buckets.setdefault(int(lb), []).append(tr)

    results = {m: [] for m in models}

    for n_per_class in sizes:
        print(f"\n--- Traces per class: {n_per_class} ---")

        # Sample subset
        sub_traces, sub_labels = [], []
        for cls in sorted(class_buckets.keys()):
            trs = class_buckets[cls]
            rng.shuffle(trs)
            selected = trs[:n_per_class]
            sub_traces.extend(selected)
            sub_labels.extend([cls] * len(selected))
        sub_labels = np.array(sub_labels)

        for model_type in models:
            cfg = configs_all[model_type]
            input_dim = cfg["input_dim"]

            if fmt == "numeric":
                X = traces_to_numeric(sub_traces, input_dim)
            else:
                X = traces_to_binary(sub_traces, input_dim)
            if fmt == "numeric":
                X = normalize_features(X, method="standard")

            accs, _, _ = run_cross_validation(
                model_type, cfg, X, sub_labels,
                n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
            )
            mean_acc = np.mean(accs)
            results[model_type].append(mean_acc)
            print(f"  {model_type.upper()}: {mean_acc:.4f}")

    # Plot
    plt.figure(figsize=(8, 5))
    for model_type in models:
        plt.plot(sizes, results[model_type], marker="o", label=model_type.upper())
    plt.xlabel("Number of traffic traces per class")
    plt.ylabel("Accuracy")
    plt.title("Impact of Data Size on Attack Accuracy (Figure 5)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "figure5_data_size_impact.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[*] Figure 5 saved to {plot_path}")

    # Save data to JSON for plot_results.py
    save_data = {"sizes": sizes}
    for m in models:
        save_data[m] = results[m]
    json_path = os.path.join(output_dir, "figure5_data_size.json")
    with open(json_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"[*] Figure 5 data saved to {json_path}")

    return results



def plot_heatmaps(data_dir, output_dir="results",
                  commands=None, n_traces=10, traffic_mode="both"):
    """
    Reproduce Figure 4: heatmaps of traffic traces per command.

    Each heatmap shows n_traces from one command, with outgoing (red)
    and incoming (blue) traffic.
    """
    os.makedirs(output_dir, exist_ok=True)

    if commands is None:
        # Paper uses these 4 commands in Figure 4
        commands = [
            "What is my sports update?",
            "What is the date tomorrow?",
            "What is my traffic report?",
            "What is the price of bitcoin?",
        ]

    # Load full dataset to find matching traces
    from defense.defense_pipeline import load_raw_dataset
    raw_traces, label_strs, _ = load_raw_dataset(data_dir)

    fig, axes = plt.subplots(len(commands), 1, figsize=(14, 3 * len(commands)))
    if len(commands) == 1:
        axes = [axes]

    for ax, cmd in zip(axes, commands):
        # Find traces matching this command (normalize underscores)
        cmd_normalized = cmd.replace(" ", "_").replace("?", "?")
        matching = []
        for trace, label in zip(raw_traces, label_strs):
            label_normalized = label.replace(" ", "_")
            if label_normalized.lower().startswith(cmd_normalized.lower()[:20]):
                matching.append(trace)
            if len(matching) >= n_traces:
                break

        if not matching:
            ax.set_title(f"{cmd} (no traces found)")
            continue

        # Build heatmap matrix
        max_len = max(len(t) for t in matching[:n_traces])
        heatmap = np.zeros((min(n_traces, len(matching)), max_len))
        for i, trace in enumerate(matching[:n_traces]):
            for j, (t, sz, d) in enumerate(trace):
                heatmap[i, j] = sz * d  # positive=outgoing, negative=incoming

        # Custom colormap: red for outgoing, blue for incoming
        vmax = max(abs(heatmap.min()), abs(heatmap.max())) or 1
        im = ax.imshow(heatmap, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(cmd, fontsize=10)
        ax.set_ylabel("Trace #")
        ax.set_xlabel("Packet index")
        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle("Figure 4: Traffic Trace Heatmaps", fontsize=12, y=1.01)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "figure4_heatmaps.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[*] Figure 4 saved to {plot_path}")


# ── Table 7 & 8: Defense evaluation ─────────────────────────────

def run_defense_evaluation(data_dir, output_dir="results",
                           epsilons=None, traffic_mode="both",
                           fmt="numeric", models=None):
    """
    Reproduce Tables 7 & 8 and Figures 7 & 8:
    Defense evaluation with different privacy parameters.

    Case 1: Train on original traffic, test on obfuscated traffic
    Case 2: Train on obfuscated traffic, test on obfuscated traffic
    """
    os.makedirs(output_dir, exist_ok=True)

    if epsilons is None:
        epsilons = [0.005, 0.05, 0.5, 5.0]
    if models is None:
        models = ["cnn", "lstm", "sae"]

    from defense.defense_pipeline import generate_obfuscated_dataset

    configs_all = {
        "cnn": CNN_CONFIG_BOTH if traffic_mode == "both" else CNN_CONFIG_INCOMING,
        "lstm": LSTM_CONFIG_BOTH if traffic_mode == "both" else LSTM_CONFIG_INCOMING,
        "sae": SAE_CONFIG_BOTH if traffic_mode == "both" else SAE_CONFIG_INCOMING,
    }

    print(f"\n{'='*70}")
    print(f"  TABLE 7 & 8: Defense Evaluation ({traffic_mode} traffic, {fmt} format)")
    print(f"{'='*70}\n")

    # Load original data
    orig_traces, orig_labels = load_dataset(data_dir, traffic_mode=traffic_mode)

    results_case1 = {m: {} for m in models}  # train original, test obfuscated
    results_case2 = {m: {} for m in models}  # train obfuscated, test obfuscated

    for eps in epsilons:
        print(f"\n--- Epsilon = {eps} ---")

        # Generate obfuscated dataset
        obf_traces, obf_labels, stats = generate_obfuscated_dataset(
            data_dir, epsilon=eps, traffic_mode=traffic_mode
        )

        for model_type in models:
            cfg = configs_all[model_type]
            input_dim = cfg["input_dim"]

            # Prepare original data
            if fmt == "numeric":
                X_orig = traces_to_numeric(orig_traces, input_dim)
                X_obf = traces_to_numeric(obf_traces, input_dim)
            else:
                X_orig = traces_to_binary(orig_traces, input_dim)
                X_obf = traces_to_binary(obf_traces, input_dim)

            X_orig = normalize_features(X_orig, method="standard")
            X_obf = normalize_features(X_obf, method="standard")

            # Case 2: Train & test on obfuscated (adaptive attacker)
            accs2, _, _ = run_cross_validation(
                model_type, cfg, X_obf, obf_labels,
                n_splits=NUM_FOLDS, random_state=RANDOM_SEED,
            )
            mean_acc2 = np.mean(accs2)
            results_case2[model_type][eps] = mean_acc2

            print(f"  {model_type.upper()}: Case2(obf→obf) = {mean_acc2:.2%}")

    # Print Table 7 summary
    print(f"\n{'='*70}")
    print(f"  TABLE 7: Defense Results (epsilon={epsilons[0]})")
    print(f"{'='*70}")
    print(f"  {'Method':<8} {'No Defense':>12} {'Case 2 (obf→obf)':>18}")
    print(f"  {'-'*40}")
    for model_type in models:
        # Run no-defense baseline if not already done
        nd = "N/A"
        c2 = f"{results_case2[model_type].get(epsilons[0], 0):.2%}"
        print(f"  {model_type.upper():<8} {nd:>12} {c2:>18}")

    # Plot Figure 7/8: accuracy vs. epsilon
    plt.figure(figsize=(8, 5))
    for model_type in models:
        accs = [results_case2[model_type].get(e, 0) for e in epsilons]
        plt.plot(epsilons, accs, marker="o", label=model_type.upper())
    plt.xlabel("Privacy parameter ε")
    plt.xscale("log")
    plt.ylabel("Accuracy")
    fmt_name = "numeric" if fmt == "numeric" else "binary"
    plt.title(f"Defense: Accuracy vs. ε ({fmt_name} format)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"figure7_defense_{fmt_name}.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[*] Plot saved to {plot_path}")

    return results_case2


# ── CLI for analysis scripts ─────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run paper analysis experiments")
    parser.add_argument("--analysis", type=str, required=True,
                        choices=["table5", "figure5", "figure4", "defense"],
                        help="Which analysis to run")
    parser.add_argument("--data_dir", type=str,
                        default="data/amazon_alexa/closed_world/gamma_100/gamma")
    parser.add_argument("--traffic", type=str, default="incoming",
                        choices=["both", "incoming"])
    parser.add_argument("--format", type=str, default="numeric",
                        choices=["numeric", "binary"])
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    if args.analysis == "table5":
        run_per_category_analysis(
            args.data_dir, args.output_dir, args.traffic, args.format
        )
    elif args.analysis == "figure5":
        run_data_size_impact(
            args.data_dir, args.output_dir, args.traffic, args.format
        )
    elif args.analysis == "figure4":
        plot_heatmaps(args.data_dir, args.output_dir)
    elif args.analysis == "defense":
        run_defense_evaluation(
            args.data_dir, args.output_dir, traffic_mode=args.traffic, fmt=args.format
        )
