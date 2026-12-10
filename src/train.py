import os
import numpy as np
import tensorflow as tf
from . import config
from .data_generation import make_dataset
from .model import build_model


def train():
    tf.keras.utils.set_random_seed(config.SEED)
    os.makedirs("results", exist_ok=True)

    print(f"[1/3] Generating data  (channel = {config.CHANNEL})")
    X_tr, y_tr, _ = make_dataset(config.NUM_TRAIN_SYMBOLS, config.TRAIN_SNR_RANGE,
                                 config.CHANNEL, config.SEED)
    X_va, y_va, _ = make_dataset(config.NUM_VAL_SYMBOLS, config.TRAIN_SNR_RANGE,
                                 config.CHANNEL, config.SEED + 1)
    print(f"      X_train {X_tr.shape}, y_train {y_tr.shape}")

    print("[2/3] Training neural network")
    model = build_model(input_dim=X_tr.shape[1], lr=config.LEARNING_RATE)
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    ]
    history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                        epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                        callbacks=callbacks, verbose=2)

    print("[3/3] Saving model ->", config.MODEL_PATH)
    model.save(config.MODEL_PATH)
    return model, history
