"""
CNN Model — Figure 9 of the paper.

Architecture (4 Conv blocks):
  Input → Conv1D → BN → MaxPool → Dropout  (×3)
        → Conv1D → BN → MaxPool →
          GlobalAveragePooling →
          Dense → BN → Dense → BN → Softmax
"""

from keras.models import Sequential
from keras.layers import (
    Conv1D, MaxPooling1D, Dropout, Dense,
    GlobalAveragePooling1D, InputLayer, BatchNormalization,
)


def build_cnn(cfg):
    """
    Build the 1-D CNN from Figure 9 using tuned hyperparameters.

    Parameters
    ----------
    cfg : dict
        One of CNN_CONFIG_BOTH or CNN_CONFIG_INCOMING from config.py
    """
    model = Sequential(name="CNN")

    model.add(InputLayer(input_shape=(cfg["input_dim"], 1)))

    # 4 convolutional blocks: Conv → BN → MaxPool → Dropout (first 3 only)
    for i in range(4):
        kwargs = {
            "filters": cfg["conv_filters"][i],
            "kernel_size": cfg["filter_sizes"][i],
            "activation": cfg["conv_activations"][i],
            "kernel_initializer": "glorot_normal",
        }
        if i == 0:
            kwargs["use_bias"] = False
        model.add(Conv1D(**kwargs))
        model.add(BatchNormalization())
        model.add(MaxPooling1D(pool_size=cfg["pool_sizes"][i]))
        # Dropout between conv blocks only (not after the 4th)
        if i < 3:
            model.add(Dropout(cfg["dropout"][i]))

    # Global Average Pooling
    model.add(GlobalAveragePooling1D())

    # Dense block: Dense1 → BN → Dense2 → BN → Softmax
    model.add(Dense(cfg["dense_size"],
                    activation=cfg.get("dense_activation", "selu"),
                    kernel_initializer="glorot_normal"))
    model.add(BatchNormalization())
    model.add(Dense(cfg.get("dense2_size", 150),
                    activation=cfg.get("dense2_activation", "selu"),
                    kernel_initializer="glorot_normal"))
    model.add(BatchNormalization())
    model.add(Dense(cfg["num_classes"], activation="softmax", dtype="float32"))

    return model
