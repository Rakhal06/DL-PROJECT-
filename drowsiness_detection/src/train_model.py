"""
Phase 4: Training Script for Drowsiness Detection
Loads collected frames, builds sequences, trains CNN+LSTM model.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import cv2
import logging
from tqdm import tqdm

# Add src to path so we can import model_arch
sys.path.append(str(Path(__file__).parent))
from model_arch import (
    build_drowsiness_model, compile_model, get_callbacks,
    IMG_HEIGHT, IMG_WIDTH, SEQUENCE_LEN
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR     = Path('data/raw')
MODELS_DIR   = Path('models')
BATCH_SIZE   = 4      # small batch — sequences are large
EPOCHS       = 50
VAL_SPLIT    = 0.2
TEST_SPLIT   = 0.1
RANDOM_SEED  = 42


# ── GPU setup ──────────────────────────────────────────────────────────────────
def setup_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logger.info(f"GPU ready: {[g.name for g in gpus]}")
    else:
        logger.info("No GPU found — using CPU (training will be slower)")


# ── Data loading ───────────────────────────────────────────────────────────────
def load_frames(data_dir: Path):
    """
    Load all frames from alert/ and drowsy/ subfolders.
    Returns lists of (image_path, label) pairs.
    """
    alert_dir  = data_dir / 'alert'
    drowsy_dir = data_dir / 'drowsy'

    samples = []
    for path in sorted(alert_dir.glob('*.jpg')):
        samples.append((path, 0))   # 0 = alert

    for path in sorted(drowsy_dir.glob('*.jpg')):
        samples.append((path, 1))   # 1 = drowsy

    logger.info(f"Found {sum(1 for _,l in samples if l==0)} alert frames")
    logger.info(f"Found {sum(1 for _,l in samples if l==1)} drowsy frames")
    return samples


def preprocess_image(img_path, height=IMG_HEIGHT, width=IMG_WIDTH):
    """Load and preprocess a single frame."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (width, height))
    img = img.astype(np.float32) / 255.0   # normalise to [0, 1]
    return img


def build_sequences(samples, seq_len=SEQUENCE_LEN):
    """
    Group consecutive same-label frames into sequences of length seq_len.
    Each sequence becomes one training sample.
    """
    # Separate by label
    alert_paths  = [p for p, l in samples if l == 0]
    drowsy_paths = [p for p, l in samples if l == 1]

    sequences, labels = [], []

    def make_seqs(paths, label):
        for i in range(0, len(paths) - seq_len + 1, seq_len // 2):   # 50 % overlap
            seq_paths = paths[i:i + seq_len]
            if len(seq_paths) < seq_len:
                break
            frames = [preprocess_image(p) for p in seq_paths]
            if any(f is None for f in frames):
                continue
            sequences.append(np.stack(frames))   # (seq_len, H, W, 3)
            labels.append(label)

    logger.info("Building sequences...")
    make_seqs(alert_paths,  0)
    make_seqs(drowsy_paths, 1)

    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels,    dtype=np.float32)

    logger.info(f"Total sequences : {len(X)}")
    logger.info(f"Alert sequences : {int((y==0).sum())}")
    logger.info(f"Drowsy sequences: {int((y==1).sum())}")
    logger.info(f"Sequence shape  : {X.shape}")
    return X, y


# ── Data augmentation ──────────────────────────────────────────────────────────
def augment_sequence(seq):
    """Apply random augmentation to a sequence (same transform for all frames)."""
    # Random horizontal flip
    if np.random.rand() < 0.5:
        seq = seq[:, :, ::-1, :]   # flip width axis

    # Random brightness
    delta = np.random.uniform(-0.15, 0.15)
    seq   = np.clip(seq + delta, 0.0, 1.0)

    # Random contrast
    factor = np.random.uniform(0.8, 1.2)
    mean   = seq.mean()
    seq    = np.clip((seq - mean) * factor + mean, 0.0, 1.0)

    return seq


# ── tf.data pipeline ───────────────────────────────────────────────────────────
def make_dataset(X, y, batch_size, augment=False, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=RANDOM_SEED)

    if augment:
        def aug_fn(x, label):
            x = tf.numpy_function(augment_sequence, [x], tf.float32)
            x.set_shape([SEQUENCE_LEN, IMG_HEIGHT, IMG_WIDTH, 3])
            return x, label
        ds = ds.map(aug_fn, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ── Plot training history ──────────────────────────────────────────────────────
def plot_history(history, save_dir=MODELS_DIR):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training History', fontsize=16)

    metrics = [
        ('accuracy',  'val_accuracy',  'Accuracy'),
        ('loss',      'val_loss',      'Loss'),
        ('auc',       'val_auc',       'AUC'),
        ('precision', 'val_precision', 'Precision'),
    ]

    for ax, (train_m, val_m, title) in zip(axes.flat, metrics):
        if train_m in history.history:
            ax.plot(history.history[train_m], label='Train', linewidth=2)
        if val_m in history.history:
            ax.plot(history.history[val_m],   label='Val',   linewidth=2, linestyle='--')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = save_dir / 'training_history.png'
    plt.savefig(out, dpi=150)
    plt.show()
    logger.info(f"Plot saved to {out}")


# ── Main training loop ─────────────────────────────────────────────────────────
def train():
    setup_gpu()

    # 1. Load data
    samples = load_frames(DATA_DIR)
    if len(samples) == 0:
        logger.error("No data found! Run collect_data.py first.")
        return

    # 2. Build sequences
    X, y = build_sequences(samples, seq_len=SEQUENCE_LEN)

    if len(X) < 10:
        logger.error(f"Only {len(X)} sequences — need more frames. "
                     "Collect at least 300 per class.")
        return

    # 3. Split: train / val / test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=VAL_SPLIT + TEST_SPLIT,
        random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT),
        random_state=RANDOM_SEED, stratify=y_temp
    )

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 4. Class weights (handles imbalance)
    cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {0: cw[0], 1: cw[1]}
    logger.info(f"Class weights: {class_weights}")

    # 5. tf.data datasets
    train_ds = make_dataset(X_train, y_train, BATCH_SIZE, augment=True,  shuffle=True)
    val_ds   = make_dataset(X_val,   y_val,   BATCH_SIZE, augment=False, shuffle=False)
    test_ds  = make_dataset(X_test,  y_test,  BATCH_SIZE, augment=False, shuffle=False)

    # 6. Build & compile model
    logger.info("Building model...")
    model = build_drowsiness_model(sequence_len=SEQUENCE_LEN)
    model = compile_model(model, learning_rate=1e-4)
    model.summary()

    # 7. Train
    logger.info("Starting training...")
    callbacks = get_callbacks(checkpoint_dir='models/checkpoints')

    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    # 8. Evaluate on test set
    logger.info("\nEvaluating on test set...")
    results = model.evaluate(test_ds, verbose=1)
    metric_names = model.metrics_names
    for name, val in zip(metric_names, results):
        logger.info(f"  Test {name}: {val:.4f}")

    # 9. Save final model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final_path = MODELS_DIR / 'drowsiness_model_final.h5'
    model.save(str(final_path), save_format='h5')
    logger.info(f"Final model saved to {final_path}")

    # 10. Plot
    plot_history(history)

    logger.info("\nTraining complete!")
    logger.info(f"Best model : models/checkpoints/best_model.h5")
    logger.info(f"Final model: {final_path}")


if __name__ == '__main__':
    train()