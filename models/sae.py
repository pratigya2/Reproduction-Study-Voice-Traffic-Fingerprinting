"""
SAE (Stacked Autoencoder) Model — Figure 11 of the paper.

Training follows two phases:
  1. Pre-train autoencoder (encoder + decoder) with MSE reconstruction loss.
  2. Build classifier (encoder + Dense head), transfer encoder weights from
     the pre-trained autoencoder, then fine-tune with cross-entropy loss.

Encoder architecture:
  Input → [Dense → BN → Dropout] × 4 → Dense(code) → BN

Decoder mirrors the encoder in reverse, reconstructing back to input_dim.

Classifier:
  Encoder → Dense(dense_size) → BN → Dense(num_classes, softmax)
"""

from keras.models import Model
from keras.layers import Input, Dense, Dropout, BatchNormalization


def _build_encoder_layers(x, cfg):
    """Apply encoder layers to tensor x. Returns encoded tensor."""
    enc_sizes = cfg["encoder_layer_sizes"]
    activations = cfg.get("sae_activations", ["elu"] * len(enc_sizes))
    dropouts = cfg.get("dropout", [0.0] * (len(enc_sizes) - 1))

    for i, units in enumerate(enc_sizes):
        act = activations[i] if i < len(activations) else "elu"
        x = Dense(units, activation=act,
                  kernel_initializer="glorot_normal")(x)
        x = BatchNormalization()(x)
        # Dropout after first N-1 layers (not the code/bottleneck layer)
        if i < len(enc_sizes) - 1 and i < len(dropouts):
            x = Dropout(dropouts[i])(x)

    return x


def _build_decoder_layers(x, cfg):
    """Decode from code back to input_dim, mirroring encoder in reverse."""
    enc_sizes = cfg["encoder_layer_sizes"]
    activations = cfg.get("sae_activations", ["elu"] * len(enc_sizes))
    dropouts = cfg.get("dropout", [0.0] * (len(enc_sizes) - 1))

    # Walk backwards through encoder layers 3, 2, 1, 0 (skip code layer)
    for i in range(len(enc_sizes) - 2, -1, -1):
        if i < len(dropouts):
            x = Dropout(dropouts[i])(x)
        act = activations[i] if i < len(activations) else "elu"
        x = Dense(enc_sizes[i], activation=act,
                  kernel_initializer="glorot_normal")(x)
        x = BatchNormalization()(x)

    # Reconstruction output
    z_act = cfg.get("decoder_output_activation", "elu")
    x = Dense(cfg["input_dim"], activation=z_act,
              kernel_initializer="glorot_normal", dtype="float32")(x)
    return x


def build_autoencoder(cfg):
    """
    Build the full autoencoder (encoder + decoder) and a separate
    encoder model that shares weights.

    Returns
    -------
    autoencoder : Model  — for reconstruction pre-training
    encoder     : Model  — to reuse in the classifier
    """
    # Build encoder as a standalone model
    enc_input = Input(shape=(cfg["input_dim"],))
    encoded = _build_encoder_layers(enc_input, cfg)
    encoder = Model(enc_input, encoded, name="encoder")

    # Build autoencoder: encoder (as sub-model) + decoder
    ae_input = Input(shape=(cfg["input_dim"],))
    ae_encoded = encoder(ae_input)
    ae_decoded = _build_decoder_layers(ae_encoded, cfg)
    autoencoder = Model(ae_input, ae_decoded, name="autoencoder")

    return autoencoder, encoder


def build_sae_classifier(encoder, cfg):
    """
    Build the classification model using a pre-trained encoder.

    Architecture:
      encoder → Dense(dense_size) → BN → Dense(num_classes, softmax)
    """
    clf_input = Input(shape=(cfg["input_dim"],))
    x = encoder(clf_input)

    x = Dense(cfg["dense_size"],
              activation=cfg.get("dense_activation", "tanh"),
              kernel_initializer="glorot_normal")(x)
    x = BatchNormalization()(x)
    x = Dense(cfg["num_classes"], activation="softmax",
              kernel_initializer="glorot_normal", dtype="float32")(x)

    classifier = Model(clf_input, x, name="sae_classifier")
    return classifier
