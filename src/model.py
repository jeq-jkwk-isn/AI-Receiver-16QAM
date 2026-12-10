"""STAGE 3 - Neural network receiver (supervised binary classification)."""
import tensorflow as tf


def build_model(input_dim=5, bits_out=4, lr=1e-3):
    inputs = tf.keras.Input(shape=(input_dim,))
    x = tf.keras.layers.Dense(128, activation="relu")(inputs)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(bits_out, activation="sigmoid")(x)  # P(bit = 1)
    model = tf.keras.Model(inputs, outputs, name="ai_receiver")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",              # same loss as standard binary classification
        metrics=[tf.keras.metrics.BinaryAccuracy(name="bit_acc")],
    )
    return model
