"""
Phase 3: Model Architecture for Drowsiness Detection
Hybrid CNN (MobileNetV2) + LSTM model
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2
import numpy as np


# ── Configuration ──────────────────────────────────────────────────────────────
IMG_HEIGHT   = 96
IMG_WIDTH    = 96
CHANNELS     = 3
SEQUENCE_LEN = 20       # number of frames the LSTM looks at
NUM_CLASSES  = 1        # binary: alert vs drowsy


# ── 1. CNN Feature Extractor (MobileNetV2) ─────────────────────────────────────
def build_cnn_extractor(input_shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS), trainable_layers=30):
    """
    Loads pretrained MobileNetV2 and adds a small feature head.
    Returns a Keras Model that maps (H, W, 3) → feature_vector.
    """
    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )

    # Freeze all layers first
    base.trainable = True
    for layer in base.layers[:-trainable_layers]:
        layer.trainable = False

    inp = layers.Input(shape=input_shape, name='cnn_input')
    x   = base(inp, training=False)
    x   = layers.GlobalAveragePooling2D(name='gap')(x)
    x   = layers.Dense(256, activation='relu',
                       kernel_regularizer=regularizers.l2(1e-4),
                       name='cnn_dense')(x)
    x   = layers.BatchNormalization(name='cnn_bn')(x)
    x   = layers.Dropout(0.3, name='cnn_drop')(x)

    return models.Model(inp, x, name='cnn_extractor')


# ── 2. Full CNN + LSTM Model ───────────────────────────────────────────────────
def build_drowsiness_model(
    sequence_len=SEQUENCE_LEN,
    img_height=IMG_HEIGHT,
    img_width=IMG_WIDTH,
    lstm_units=128,
    dropout_rate=0.4
):
    """
    Builds the full sequence model:
      Input : (sequence_len, H, W, 3)
      Output: scalar sigmoid — 0 = alert, 1 = drowsy
    """
    cnn = build_cnn_extractor(
        input_shape=(img_height, img_width, CHANNELS),
        trainable_layers=30
    )

    # Sequence input
    seq_input = layers.Input(
        shape=(sequence_len, img_height, img_width, CHANNELS),
        name='sequence_input'
    )

    # Apply CNN to every frame in the sequence
    cnn_features = layers.TimeDistributed(cnn, name='time_distributed_cnn')(seq_input)

    # LSTM layers — captures temporal drift
    x = layers.LSTM(lstm_units, return_sequences=True,
                    dropout=dropout_rate, recurrent_dropout=0.2,
                    name='lstm_1')(cnn_features)
    x = layers.LSTM(64, return_sequences=False,
                    dropout=dropout_rate, recurrent_dropout=0.2,
                    name='lstm_2')(x)

    # Classification head
    x = layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4),
                     name='fc_1')(x)
    x = layers.BatchNormalization(name='fc_bn')(x)
    x = layers.Dropout(dropout_rate, name='fc_drop')(x)
    output = layers.Dense(NUM_CLASSES, activation='sigmoid', name='output')(x)

    model = models.Model(inputs=seq_input, outputs=output, name='drowsiness_detector')
    return model


# ── 3. Compile helper ──────────────────────────────────────────────────────────
def compile_model(model, learning_rate=1e-4):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    return model


# ── 4. Callbacks ───────────────────────────────────────────────────────────────
def get_callbacks(checkpoint_dir='models/checkpoints'):
    import os
    os.makedirs(checkpoint_dir, exist_ok=True)

    callbacks = [
        # Save best model
        tf.keras.callbacks.ModelCheckpoint(
            filepath=f'{checkpoint_dir}/best_model.h5',
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        # Stop early if no improvement
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce LR on plateau
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        # TensorBoard logs
        tf.keras.callbacks.TensorBoard(
            log_dir='models/logs',
            histogram_freq=1
        )
    ]
    return callbacks


# ── 5. Quick sanity check ──────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Building model...")
    model = build_drowsiness_model()
    model = compile_model(model)
    model.summary()

    # Check CNN extractor separately
    cnn = build_cnn_extractor()
    print(f"\nCNN extractor output shape : {cnn.output_shape}")
    print(f"Full model input  shape    : {model.input_shape}")
    print(f"Full model output shape    : {model.output_shape}")

    # Dummy forward pass to verify shapes
    dummy = np.zeros((1, SEQUENCE_LEN, IMG_HEIGHT, IMG_WIDTH, CHANNELS), dtype=np.float32)
    pred  = model.predict(dummy, verbose=0)
    print(f"\nDummy prediction (should be ~0.5): {pred[0][0]:.4f}")
    print("\nModel architecture OK!")