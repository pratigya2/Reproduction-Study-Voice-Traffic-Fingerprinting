"""
Training and evaluation pipeline with 5-fold cross-validation.

Reproduces the paper's experimental setup:
  - 5-fold CV  (64% train / 16% val / 20% test)
  - Early stopping: patience=10, monitor=val_accuracy
  - Max 500 epochs
  - SAE: autoencoder pre-training → classifier fine-tuning with LR decay

Training histories (loss / accuracy curves) are saved per-fold to
  results/<experiment_tag>/histories/
as JSON files, for later plotting with plot_results.py.
"""

import json
import os
import pickle
import shutil
import numpy as np
import tensorflow as tf
from keras.optimizers import Adam, Adamax, Adadelta, SGD
from keras.callbacks import EarlyStopping, LearningRateScheduler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from models.cnn import build_cnn
from models.lstm import build_lstm
from models.sae import build_autoencoder, build_sae_classifier
from models.ensemble import averaging_ensemble, weighted_ensemble
from utils.data_utils import (
    prepare_data, get_kfold_splits, normalize_features,
    traces_to_numeric, traces_to_binary,
)


# ═══════════════════════════════════════════════════════════════════
# SafeModelCheckpoint — Workaround for h5py 3.16 + Keras 2.10 bug
# ═══════════════════════════════════════════════════════════════════

class SafeModelCheckpoint(tf.keras.callbacks.Callback):
    """ModelCheckpoint replacement that avoids HDF5 'name already exists' bug.

    Saves weights to .h5 (stable path) and architecture to .json.
    This avoids the h5py 3.16 + Keras 2.10 incompatibility with .keras format.
    """

    def __init__(self, filepath, monitor="val_loss", save_best_only=False,
                 mode="auto", verbose=1):
        super().__init__()
        base = os.path.splitext(os.path.abspath(filepath))[0]
        self.weights_path = base + ".weights.h5"
        self.arch_path = base + ".arch.json"
        os.makedirs(os.path.dirname(self.weights_path), exist_ok=True)
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.verbose = verbose

        if mode == "min" or (mode == "auto" and "loss" in monitor):
            self.monitor_op = lambda a, b: a < b
            self.best = float("inf")
        else:
            self.monitor_op = lambda a, b: a > b
            self.best = float("-inf")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return

        if self.save_best_only and not self.monitor_op(current, self.best):
            if self.verbose:
                print(f"\nEpoch {epoch + 1}: {self.monitor} did not improve "
                      f"from {self.best:.5f}")
            return

        if self.save_best_only:
            prev_best = self.best
            self.best = current

        try:
            os.makedirs(os.path.dirname(self.weights_path), exist_ok=True)

            # Atomic write: save to temp file, then rename
            tmp_weights = self.weights_path + ".tmp"
            if os.path.exists(tmp_weights):
                os.remove(tmp_weights)
            self.model.save_weights(tmp_weights)
            if os.path.exists(self.weights_path):
                os.remove(self.weights_path)
            shutil.move(tmp_weights, self.weights_path)

            # Save architecture as JSON (small, fast, no HDF5)
            with open(self.arch_path, "w") as f:
                f.write(self.model.to_json())

            if self.verbose:
                if self.save_best_only:
                    print(f"\nEpoch {epoch + 1}: {self.monitor} improved from "
                          f"{prev_best:.5f} to {current:.5f}, saving checkpoint")
                else:
                    print(f"\nEpoch {epoch + 1}: saving checkpoint to "
                          f"{self.weights_path}")
        except Exception as e:
            print(f"\n[Warning] SafeModelCheckpoint save failed: {e}")
            tmp = self.weights_path + ".tmp"
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


# ═══════════════════════════════════════════════════════════════════
# Checkpoint / State Persistence (for mid-training resume)
# ═══════════════════════════════════════════════════════════════════

def _save_training_state(save_dir, model_type, fold_idx, epoch,
                         best_acc, phase="clf"):
    """Save training state for resume capability."""
    if save_dir is None:
        return
    state_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(state_dir, exist_ok=True)

    state = {
        "model_type": model_type,
        "fold_idx": fold_idx,
        "epoch": epoch,
        "best_acc": best_acc,
        "phase": phase,
    }
    state_path = os.path.join(
        state_dir, f"{model_type}_fold{fold_idx+1}_{phase}_state.pkl"
    )
    with open(state_path, "wb") as f:
        pickle.dump(state, f)


def _load_training_state(save_dir, model_type, fold_idx, phase="clf"):
    """Load training state if exists."""
    if save_dir is None:
        return None
    state_path = os.path.join(
        save_dir, "checkpoints",
        f"{model_type}_fold{fold_idx+1}_{phase}_state.pkl",
    )
    if os.path.exists(state_path):
        with open(state_path, "rb") as f:
            return pickle.load(f)
    return None


def _load_checkpoint_if_exists(save_dir, model_type, fold_idx, phase="clf"):
    """Load checkpoint model and return (model, initial_epoch) if exists.

    Looks for SafeModelCheckpoint format (weights.h5 + arch.json) first,
    then falls back to legacy .keras format for backward compatibility.
    """
    if save_dir is None:
        return None, 0

    checkpoint_dir = os.path.join(save_dir, "checkpoints")

    # Determine base name for checkpoint
    if model_type == "sae" and phase in ("clf", "ae"):
        base_name = f"sae_fold{fold_idx+1}_{phase}_checkpoint"
    elif phase == "ae":
        base_name = f"{model_type}_fold{fold_idx+1}_ae_checkpoint"
    else:
        base_name = f"{model_type}_fold{fold_idx+1}_checkpoint"

    weights_path = os.path.join(checkpoint_dir, base_name + ".weights.h5")
    arch_path = os.path.join(checkpoint_dir, base_name + ".arch.json")
    legacy_path = os.path.join(checkpoint_dir, base_name + ".keras")

    def _get_epoch_from_history():
        hist_path = os.path.join(
            save_dir, "histories",
            f"{model_type}_fold{fold_idx+1}_{phase}.json",
        )
        if os.path.exists(hist_path):
            with open(hist_path, "r") as f:
                hist_data = json.load(f)
                if "loss" in hist_data:
                    return len(hist_data["loss"])
        return 0

    # Try new format first: weights.h5 + arch.json
    if os.path.exists(weights_path) and os.path.exists(arch_path):
        print(f"  [RESUME] Loading checkpoint weights: {weights_path}")
        try:
            from keras.models import model_from_json
            with open(arch_path, "r") as f:
                model = model_from_json(f.read())
            model.load_weights(weights_path)
            initial_epoch = _get_epoch_from_history()
            print(f"  [RESUME] Resuming from epoch {initial_epoch}")
            return model, initial_epoch
        except Exception as e:
            print(f"  [RESUME] Failed to load weights checkpoint: {e}")
            return None, 0

    # Fall back to legacy .keras format
    if os.path.exists(legacy_path):
        from keras.models import load_model as keras_load_model
        print(f"  [RESUME] Loading legacy checkpoint: {legacy_path}")
        try:
            model = keras_load_model(legacy_path)
            initial_epoch = _get_epoch_from_history()
            print(f"  [RESUME] Resuming from epoch {initial_epoch}")
            return model, initial_epoch
        except Exception as e:
            print(f"  [RESUME] Failed to load legacy checkpoint: {e}")
            return None, 0

    return None, 0


def _save_history(history, save_dir, model_type, fold_idx, phase="clf"):
    """Save training history (loss/acc per epoch) to a JSON file."""
    if save_dir is None:
        return
    hist_dir = os.path.join(save_dir, "histories")
    os.makedirs(hist_dir, exist_ok=True)

    data = {}
    for key, vals in history.history.items():
        data[key] = [float(v) for v in vals]

    fname = f"{model_type}_fold{fold_idx+1}_{phase}.json"
    path = os.path.join(hist_dir, fname)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  [History] Saved → {path}")


def _save_model(model, save_dir, model_type, fold_idx=None, tag="best"):
    """Save a trained Keras model for future inference.

    Tries multiple save strategies for maximum compatibility:
      1. .keras format (recommended for TF 2.16+)
      2. .h5 format (legacy, broad compatibility)
      3. Weights + architecture separately
      4. SavedModel directory format (no HDF5)
    """
    if save_dir is None:
        return
    model_dir = os.path.join(save_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    if fold_idx is not None:
        fname = f"{model_type}_fold{fold_idx+1}"
    else:
        fname = f"{model_type}_{tag}"

    saved = False

    # Strategy 1: .keras format
    if not saved:
        keras_path = os.path.join(model_dir, f"{fname}.keras")
        try:
            model.save(keras_path)
            print(f"  [Model] Saved → {keras_path}")
            saved = True
        except Exception as e:
            print(f"  [Warning] model.save(.keras) failed: {e}")

    # Strategy 2: .h5 format
    if not saved:
        h5_path = os.path.join(model_dir, f"{fname}.h5")
        try:
            model.save(h5_path)
            print(f"  [Model] Saved → {h5_path}")
            saved = True
        except Exception as e:
            print(f"  [Warning] model.save(.h5) failed: {e}")

    # Strategy 3: weights + architecture separately
    if not saved:
        try:
            weights_path = os.path.join(model_dir, f"{fname}.weights.h5")
            arch_path = os.path.join(model_dir, f"{fname}.arch.json")
            model.save_weights(weights_path)
            with open(arch_path, "w") as f:
                f.write(model.to_json())
            print(f"  [Model] Saved weights+arch → {weights_path}")
            saved = True
        except Exception as e:
            print(f"  [Warning] save_weights also failed: {e}")

    # Strategy 4: SavedModel format (directory-based, no HDF5)
    if not saved:
        try:
            sm_path = os.path.join(model_dir, f"{fname}_savedmodel")
            model.save(sm_path, save_format="tf")
            print(f"  [Model] Saved (SavedModel) → {sm_path}")
            saved = True
        except Exception as e:
            print(f"  [Warning] SavedModel also failed: {e}")

    if not saved:
        print(f"  [ERROR] Could not save model {fname} in any format!")


def get_optimizer(cfg):
    """
    Return the Keras optimizer specified in config.

    Original code passes optimizer name as string to model.compile().
    For Adamax/Adam/Adadelta, Keras uses its default learning rates.
    For SGD (used by CNN incoming), the original code passes explicit LR.
    For SAE, the original code also passes explicit LR via optimizer string
    but Keras uses defaults when name-string is passed. We replicate exactly.
    """
    name = cfg.get("optimizer", "adam").lower()
    lr = cfg.get("learning_rate", None)

    if name == "sgd":
        # Original code uses explicit learning_rate for SGD
        return SGD(learning_rate=lr if lr else 0.01)
    elif name == "adamax":
        return Adamax()   # Keras default lr=0.002
    elif name == "adadelta":
        return Adadelta()  # Keras default lr=1.0 (orig uses lr=0.1 but passes as string)
    elif name == "adam":
        return Adam()      # Keras default lr=0.001
    else:
        return Adam()


def _lr_schedule(decay):
    """
    LR schedule from the paper: multiply LR by decay factor every 20 epochs.
    Used for:
      - CNN/LSTM: ONLY when optimizer == SGD (original code condition)
      - SAE: ALWAYS applied (original code has no SGD check for SAE)
    """
    def scheduler(epoch, lr):
        if epoch > 0 and epoch % 20 == 0:
            return lr * decay
        return lr
    return scheduler


def _make_tf_dataset(X, y, batch_size, shuffle=True):
    """Create an optimized tf.data.Dataset with prefetching."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(
            buffer_size=min(len(X), 50000),
            reshuffle_each_iteration=True,
        )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(model_type, cfg):
    """Build and compile the specified model (CNN or LSTM only)."""
    if model_type == "cnn":
        model = build_cnn(cfg)
    elif model_type == "lstm":
        model = build_lstm(cfg)
    else:
        raise ValueError("Use train_sae_fold for SAE, not build_model")

    model.compile(
        optimizer=get_optimizer(cfg),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_single_fold(model_type, cfg, X_train, y_train, X_val, y_val,
                      save_dir=None, fold_idx=0):
    """
    Train one model on one fold.

    For SAE, delegates to train_sae_fold which handles
    autoencoder pre-training + classifier fine-tuning.

    Returns
    -------
    model : trained Keras model
    history : training history
    """
    if model_type == "sae":
        return train_sae_fold(cfg, X_train, y_train, X_val, y_val,
                              save_dir=save_dir, fold_idx=fold_idx)

    num_classes = cfg["num_classes"]
    X_tr, y_tr = prepare_data(X_train, y_train, model_type, num_classes)
    X_v, y_v = prepare_data(X_val, y_val, model_type, num_classes)

    # Try to load checkpoint if exists
    model, initial_epoch = _load_checkpoint_if_exists(
        save_dir, model_type, fold_idx, phase="clf"
    )

    if model is None:
        model = build_model(model_type, cfg)
        initial_epoch = 0
    else:
        # Recompile after loading from weights checkpoint
        model.compile(
            optimizer=get_optimizer(cfg),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        print(f"  [RESUME] Continuing training from epoch {initial_epoch}")

    callbacks = []

    # ModelCheckpoint: save model every epoch to prevent training loss
    if save_dir is not None:
        checkpoint_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"{model_type}_fold{fold_idx+1}_checkpoint.keras",
        )
        callbacks.append(SafeModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=False,
            verbose=1,
        ))

    # LR scheduling: original code only applies this when optimizer is SGD
    if cfg.get("optimizer", "").upper() == "SGD":
        callbacks.append(
            LearningRateScheduler(_lr_schedule(cfg.get("decay", 0.1)))
        )

    callbacks.append(EarlyStopping(
        monitor="val_accuracy",
        patience=cfg.get("early_stop_patience", 10),
        restore_best_weights=True,
        verbose=1,
    ))

    batch_size = cfg.get("batch_size", 70)
    train_ds = _make_tf_dataset(X_tr, y_tr, batch_size, shuffle=True)
    val_ds = _make_tf_dataset(X_v, y_v, batch_size, shuffle=False)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.get("epochs", 500),
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    _save_history(history, save_dir, model_type, fold_idx, phase="clf")

    return model, history


def train_sae_fold(cfg, X_train, y_train, X_val, y_val,
                   save_dir=None, fold_idx=0):
    """
    Train the SAE following the paper's two-phase approach (Figure 11):
      Phase 1 — Pre-train autoencoder on reconstruction (MSE loss)
      Phase 2 — Build classifier with pre-trained encoder, fine-tune

    Both phases use the paper's LR scheduling (decay every 20 epochs).
    The original code uses validation_split=0.2 inside model.fit(),
    so we combine train+val into one set and let Keras handle the split,
    matching the original behavior exactly.
    """
    num_classes = cfg["num_classes"]
    decay = cfg.get("decay", 0.3)
    patience = cfg.get("early_stop_patience", 6)
    ae_epochs = cfg.get("ae_epochs", cfg.get("epochs", 500))
    clf_epochs = cfg.get("epochs", 500)
    ae_batch_size = cfg.get("ae_batch_size", cfg.get("batch_size", 110))
    clf_batch_size = cfg.get("batch_size", 110)

    # Combine train + val — original code uses validation_split=0.2
    X_combined = np.concatenate([X_train, X_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)

    # ── Phase 1: Autoencoder pre-training ──────────────────────
    print("  [SAE] Phase 1: Pre-training autoencoder...")

    # Try to load checkpoint for autoencoder phase
    autoencoder, ae_initial_epoch = _load_checkpoint_if_exists(
        save_dir, "sae", fold_idx, phase="ae"
    )

    if autoencoder is None:
        autoencoder, encoder = build_autoencoder(cfg)
        autoencoder.compile(optimizer=get_optimizer(cfg), loss="mse")
        ae_initial_epoch = 0
    else:
        autoencoder.compile(optimizer=get_optimizer(cfg), loss="mse")
        # Extract encoder from loaded autoencoder
        num_encoder_layers = len(cfg["encoder_layer_sizes"])
        from keras.models import Model
        encoder = Model(
            inputs=autoencoder.input,
            outputs=autoencoder.layers[num_encoder_layers].output,
            name="encoder",
        )
        print(f"  [SAE] Resuming autoencoder from epoch {ae_initial_epoch}")

    ae_callbacks = [
        EarlyStopping(monitor="val_loss", mode="min",
                      patience=patience, restore_best_weights=True, verbose=1),
        LearningRateScheduler(_lr_schedule(decay)),
    ]

    # Add checkpoint for autoencoder phase
    if save_dir is not None:
        checkpoint_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        ae_checkpoint_path = os.path.join(
            checkpoint_dir,
            f"sae_fold{fold_idx+1}_ae_checkpoint.keras",
        )
        ae_callbacks.append(SafeModelCheckpoint(
            filepath=ae_checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ))

    ae_history = autoencoder.fit(
        X_combined, X_combined,
        validation_split=0.2,
        epochs=ae_epochs,
        initial_epoch=ae_initial_epoch,
        batch_size=ae_batch_size,
        callbacks=ae_callbacks,
        shuffle=True,
        verbose=1,
    )

    _save_history(ae_history, save_dir, "sae", fold_idx, phase="ae")

    # ── Phase 2: Classifier fine-tuning ────────────────────────
    print("  [SAE] Phase 2: Fine-tuning classifier...")

    # Try to load checkpoint for classifier phase
    classifier, clf_initial_epoch = _load_checkpoint_if_exists(
        save_dir, "sae", fold_idx, phase="clf"
    )

    if classifier is None:
        classifier = build_sae_classifier(encoder, cfg)
        classifier.compile(
            optimizer=get_optimizer(cfg),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        clf_initial_epoch = 0
    else:
        classifier.compile(
            optimizer=get_optimizer(cfg),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        print(f"  [SAE] Resuming classifier from epoch {clf_initial_epoch}")

    # Transfer encoder weights from autoencoder to classifier
    # Original code: for l1, l2 in zip(full_model.layers[:LayNum], autoencoder.layers[:LayNum]):
    #                    l1.set_weights(l2.get_weights())
    # Since we use encoder as a sub-model, weights are shared automatically.

    from keras.utils import to_categorical
    y_cat = to_categorical(y_combined, num_classes=num_classes)

    clf_callbacks = [
        EarlyStopping(monitor="val_accuracy", mode="max",
                      patience=patience, restore_best_weights=True, verbose=1),
        LearningRateScheduler(_lr_schedule(decay)),
    ]

    # Add checkpoint for classifier phase
    if save_dir is not None:
        checkpoint_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        clf_checkpoint_path = os.path.join(
            checkpoint_dir,
            f"sae_fold{fold_idx+1}_clf_checkpoint.keras",
        )

        # Clean up old checkpoint files when starting fresh
        if clf_initial_epoch == 0:
            for ext in [".keras", ".weights.h5", ".arch.json",
                        ".weights.h5.tmp"]:
                old_file = os.path.join(
                    checkpoint_dir,
                    f"sae_fold{fold_idx+1}_clf_checkpoint{ext}",
                )
                if os.path.exists(old_file):
                    try:
                        os.remove(old_file)
                    except OSError:
                        pass

        clf_callbacks.append(SafeModelCheckpoint(
            filepath=clf_checkpoint_path,
            monitor="val_accuracy",
            save_best_only=False,
            verbose=1,
        ))

    history = classifier.fit(
        X_combined, y_cat,
        validation_split=0.2,
        epochs=clf_epochs,
        initial_epoch=clf_initial_epoch,
        batch_size=clf_batch_size,
        callbacks=clf_callbacks,
        shuffle=True,
        verbose=1,
    )

    _save_history(history, save_dir, "sae", fold_idx, phase="clf")

    return classifier, history


def evaluate_model(model, model_type, X_test, y_test, num_classes):
    """Evaluate a model on test data and return accuracy + predictions."""
    X_t, y_t = prepare_data(X_test, y_test, model_type, num_classes)
    y_pred_proba = model.predict(X_t)
    y_pred = np.argmax(y_pred_proba, axis=1)
    acc = accuracy_score(y_test, y_pred)
    return acc, y_pred, y_pred_proba


def run_cross_validation(model_type, cfg, X, y, n_splits=5, random_state=42,
                         save_dir=None, resume_fold=0):
    """
    Run 5-fold CV for a single model type.

    Parameters
    ----------
    save_dir : str or None
        Directory to save per-fold training histories. If None, histories
        are not saved. Example: "results/ae_both_numeric"
    resume_fold : int
        1-based fold to resume from. Folds before this are loaded from
        saved models instead of retraining. 0 means train all folds.

    Returns
    -------
    fold_accuracies : list of float
    all_y_true : np.ndarray
    all_y_pred : np.ndarray
    """
    from keras.models import load_model as keras_load_model

    fold_accuracies = []
    all_y_true, all_y_pred = [], []
    best_acc = -1.0
    best_model = None

    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(
        get_kfold_splits(X, y, n_splits, random_state)
    ):
        fold_num = fold_idx + 1
        print(f"\n{'='*60}")
        print(f"  {model_type.upper()} — Fold {fold_num}/{n_splits}")
        print(f"{'='*60}")
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

        X_test, y_test = X[test_idx], y[test_idx]

        # ── Check if fold already completed (check all save formats) ──
        model_dir = os.path.join(save_dir or "", "models")
        fold_name = f"{model_type}_fold{fold_num}"
        saved_path = None

        # Check .keras and .h5 formats
        for ext in [".keras", ".h5"]:
            p = os.path.join(model_dir, fold_name + ext)
            if os.path.exists(p):
                saved_path = p
                break

        # Check weights+arch format
        if saved_path is None:
            w_path = os.path.join(model_dir, fold_name + ".weights.h5")
            a_path = os.path.join(model_dir, fold_name + ".arch.json")
            if os.path.exists(w_path) and os.path.exists(a_path):
                saved_path = w_path

        # Check SavedModel directory
        if saved_path is None:
            sm_path = os.path.join(model_dir, fold_name + "_savedmodel")
            if os.path.isdir(sm_path):
                saved_path = sm_path

        if saved_path is not None:
            print(f"  [SKIP] Fold {fold_num} already completed, "
                  f"loading saved model: {saved_path}")
            try:
                if saved_path.endswith(".weights.h5"):
                    from keras.models import model_from_json
                    a_path = saved_path.replace(".weights.h5", ".arch.json")
                    with open(a_path, "r") as f:
                        model = model_from_json(f.read())
                    model.load_weights(saved_path)
                else:
                    model = keras_load_model(saved_path)

                acc, y_pred, _ = evaluate_model(
                    model, model_type, X_test, y_test, cfg["num_classes"]
                )
                if acc > best_acc:
                    best_acc = acc
                    best_model = model
                fold_accuracies.append(acc)
                all_y_true.extend(y_test.tolist())
                all_y_pred.extend(y_pred.tolist())
                print(f"  Fold {fold_num} Accuracy (loaded): {acc:.4f}")
                continue
            except Exception as e:
                print(f"  [Warning] Failed to load saved model: {e}")
                print(f"  [Warning] Will retrain fold {fold_num} from scratch")

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        model, history = train_single_fold(
            model_type, cfg, X_train, y_train, X_val, y_val,
            save_dir=save_dir, fold_idx=fold_idx,
        )

        acc, y_pred, _ = evaluate_model(
            model, model_type, X_test, y_test, cfg["num_classes"]
        )

        # Save per-fold model
        _save_model(model, save_dir, model_type, fold_idx=fold_idx)

        # Track best fold
        if acc > best_acc:
            best_acc = acc
            best_model = model

        fold_accuracies.append(acc)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(f"  Fold {fold_num} Accuracy: {acc:.4f}")

    mean_acc = np.mean(fold_accuracies)
    var_acc = np.var(fold_accuracies)
    print(f"\n{model_type.upper()} — Mean Accuracy: {mean_acc:.4f}  Variance: {var_acc:.6f}")

    # Save best-fold model for inference
    if best_model is not None:
        _save_model(best_model, save_dir, model_type, tag="best")
        best_fold = int(np.argmax(fold_accuracies)) + 1
        print(f"  [Model] Best fold: {best_fold} (acc={best_acc:.4f})")

    # Save fold results
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        result_data = {
            "model": model_type,
            "fold_accuracies": fold_accuracies,
            "mean_accuracy": float(mean_acc),
            "variance": float(var_acc),
        }
        result_path = os.path.join(save_dir, f"{model_type}_results.json")
        with open(result_path, "w") as f:
            json.dump(result_data, f, indent=2)
        print(f"  [Results] Saved → {result_path}")

    return fold_accuracies, np.array(all_y_true), np.array(all_y_pred)


def run_ensemble_evaluation(configs, X, y, n_splits=5, random_state=42,
                            ensemble_weights=None, save_dir=None):
    """
    Train CNN, LSTM, SAE on each fold and compute ensemble predictions.

    Parameters
    ----------
    configs : dict
        {"cnn": cnn_cfg, "lstm": lstm_cfg, "sae": sae_cfg}
    ensemble_weights : list of float or None
        Weights for weighted ensemble. If None, uses [0.35, 0.35, 0.30].

    Returns
    -------
    results : dict with per-model and ensemble accuracies
    """
    if ensemble_weights is None:
        ensemble_weights = [0.35, 0.35, 0.30]

    model_types = ["cnn", "lstm", "sae"]
    results = {mt: [] for mt in model_types}
    results["averaging_ensemble"] = []
    results["weighted_ensemble"] = []
    best_models = {mt: (None, -1.0) for mt in model_types}  # (model, acc)

    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(
        get_kfold_splits(X, y, n_splits, random_state)
    ):
        print(f"\n{'='*60}")
        print(f"  ENSEMBLE — Fold {fold_idx + 1}/{n_splits}")
        print(f"{'='*60}")

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        preds_proba = []

        for mt in model_types:
            cfg = configs[mt]
            dim = cfg["input_dim"]
            # Truncate X to this model's expected input dimension
            X_tr_mt = X_train[:, :dim]
            X_v_mt = X_val[:, :dim]
            X_te_mt = X_test[:, :dim]
            model, _ = train_single_fold(mt, cfg, X_tr_mt, y_train, X_v_mt, y_val,
                                         save_dir=save_dir, fold_idx=fold_idx)
            acc, _, y_proba = evaluate_model(model, mt, X_te_mt, y_test, cfg["num_classes"])
            results[mt].append(acc)
            preds_proba.append(y_proba)
            print(f"  {mt.upper()} Fold {fold_idx+1} Acc: {acc:.4f}")

            # Track best-fold model per model type
            if acc > best_models[mt][1]:
                best_models[mt] = (model, acc)

        # Averaging ensemble
        ae_pred = averaging_ensemble(preds_proba)
        ae_acc = accuracy_score(y_test, ae_pred)
        results["averaging_ensemble"].append(ae_acc)

        # Weighted ensemble
        we_pred = weighted_ensemble(preds_proba, ensemble_weights)
        we_acc = accuracy_score(y_test, we_pred)
        results["weighted_ensemble"].append(we_acc)

        print(f"  AE Acc: {ae_acc:.4f}  |  WE Acc: {we_acc:.4f}")

    # Summary
    print(f"\n{'='*60}")
    print("  ENSEMBLE SUMMARY")
    print(f"{'='*60}")
    for key in results:
        accs = results[key]
        print(f"  {key:>22s}: Mean={np.mean(accs):.4f}  Var={np.var(accs):.6f}")

    # Save best-fold model for each sub-model (for inference)
    for mt in model_types:
        best_model, best_acc = best_models[mt]
        if best_model is not None:
            _save_model(best_model, save_dir, mt, tag="best")
            print(f"  [Model] {mt.upper()} best acc={best_acc:.4f}")

    # Save ensemble results
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        ens_data = {}
        for key, accs in results.items():
            ens_data[key] = {
                "fold_accuracies": accs,
                "mean_accuracy": float(np.mean(accs)),
                "variance": float(np.var(accs)),
            }
        result_path = os.path.join(save_dir, "ensemble_results.json")
        with open(result_path, "w") as f:
            json.dump(ens_data, f, indent=2)
        print(f"  [Results] Saved → {result_path}")

    return results


def print_classification_report(y_true, y_pred, num_classes):
    """Print detailed classification metrics."""
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=4,
                                zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    print(f"Confusion matrix shape: {cm.shape}")
    return cm


def print_open_world_report(y_true, y_pred, fold_accuracies=None):
    """
    Print open-world binary classification metrics: ACC, TPR, FPR.

    Convention: 1 = monitored (positive), 0 = unmonitored (negative).
    TPR = TP / (TP + FN)  — fraction of monitored correctly identified.
    FPR = FP / (FP + TN)  — fraction of unmonitored wrongly flagged.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # cm[actual][predicted]:   [[TN, FP], [FN, TP]]
    TN, FP = cm[0, 0], cm[0, 1]
    FN, TP = cm[1, 0], cm[1, 1]

    acc = accuracy_score(y_true, y_pred)
    tpr = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0

    print("\nOpen-World Binary Classification Results:")
    print(f"  ACC : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"  TPR : {tpr:.4f}  ({tpr * 100:.2f}%)")
    print(f"  FPR : {fpr:.4f}  ({fpr * 100:.2f}%)")
    if fold_accuracies is not None:
        print(f"  Per-fold ACC: {[round(a, 4) for a in fold_accuracies]}")
        print(f"  Mean ACC: {np.mean(fold_accuracies):.4f}  Var: {np.var(fold_accuracies):.2e}")
    return acc, tpr, fpr
