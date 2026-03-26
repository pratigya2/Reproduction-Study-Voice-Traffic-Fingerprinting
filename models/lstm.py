"""
LSTM Model — Figure 10 of the paper.

Architecture:
  Input → [LSTM → Dropout] × 5 →
          Dense → Dense(Softmax)

The first N-1 LSTM layers use return_sequences=True to pass full
sequences to the next layer.  The last LSTM uses return_sequences=False,
outputting a single vector (batch, units) — no Flatten needed.
"""

from keras.models import Sequential
from keras.layers import (
    LSTM as KerasLSTM, Dropout, Dense, InputLayer,
)


def build_lstm(cfg):
    """
    Build the stacked LSTM from Figure 10 using tuned hyperparameters.

    Parameters
    ----------
    cfg : dict
        One of LSTM_CONFIG_BOTH or LSTM_CONFIG_INCOMING from config.py
    """
    model = Sequential(name="LSTM")

    num_lstm = len(cfg["lstm_layer_sizes"])
    activations = cfg.get("lstm_activations", ["tanh"] * num_lstm)

    model.add(InputLayer(input_shape=(cfg["input_dim"], 1)))

    # Stacked LSTM layers — return_sequences=True for all but the last
    for i in range(num_lstm):
        dropout_rate = cfg["dropout"][min(i, len(cfg["dropout"]) - 1)]

        # Only the last LSTM should output a single vector (return_sequences=False)
        is_last_lstm = (i == num_lstm - 1)

        model.add(KerasLSTM(
            units=cfg["lstm_layer_sizes"][i],
            activation=activations[min(i, len(activations) - 1)],
            recurrent_activation=cfg.get("recurrent_activation", "sigmoid"),
            return_sequences=(not is_last_lstm),
            # dropout parameter removed to enable cuDNN acceleration
            kernel_initializer="glorot_normal",
        ))
        model.add(Dropout(dropout_rate))  # Use separate Dropout layer instead

    # No Flatten needed — final LSTM outputs 2-D (batch, units) directly
    model.add(Dense(cfg["dense_size"],
                    activation=cfg.get("dense_activation", "selu"),
                    kernel_initializer="glorot_normal"))

    # Extra dropout after Dense if more dropout values than LSTM layers
    if len(cfg["dropout"]) > num_lstm:
        model.add(Dropout(cfg["dropout"][-1]))

    model.add(Dense(cfg["num_classes"], activation="softmax",
                    kernel_initializer="glorot_normal", dtype="float32"))

    return model
