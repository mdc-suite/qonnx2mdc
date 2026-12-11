"""Train a small quantized CNN on MNIST with QKeras and export it to QONNX.

    python train.py [--epochs 2] [--out .]

Writes model.onnx (the QONNX model), test_images.npy (200 MNIST test images, NHWC as the model input) and
test_labels.npy. Needs requirements-examples.txt (TensorFlow, QKeras, tf2onnx).
"""
import argparse
import os

import numpy as np


def build_model(conv_bits=(8, 8), act_bits=8, dense_bits=8):
    """Conv 3x3 (16) -> ReLU -> MaxPool -> Conv 3x3 (16) -> ReLU -> MaxPool -> Dense (10).
    `conv_bits`: weight bits of the two Conv layers. Every quantizer has a power-of-two scale, so each tensor
    maps exactly onto an ap_fixed type."""
    from qkeras import QActivation, QConv2D, QDense, quantized_bits, quantized_relu
    from tensorflow.keras.layers import Flatten, Input, MaxPooling2D
    from tensorflow.keras.models import Model

    def weights(bits):
        return quantized_bits(bits=bits, integer=0, alpha=1)

    x = x_in = Input(shape=(28, 28, 1), name="image")
    for i, bits in enumerate(conv_bits):
        x = QConv2D(16, (3, 3), padding="same", name=f"conv{i}",
                    kernel_quantizer=weights(bits), bias_quantizer=weights(bits))(x)
        x = QActivation(quantized_relu(bits=act_bits, integer=3), name=f"relu{i}")(x)
        x = MaxPooling2D((2, 2), name=f"pool{i}")(x)
    x = Flatten(name="flatten")(x)
    x = QDense(10, name="dense", kernel_quantizer=weights(dense_bits), bias_quantizer=weights(dense_bits))(x)
    return Model(x_in, x, name="mnist_cnn")


def load_mnist():
    from tensorflow.keras.datasets import mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return (x_train[..., None] / 255.0).astype(np.float32), y_train, (x_test[..., None] / 255.0).astype(np.float32), y_test


def fit(model, x, y, x_val, y_val, epochs, lr=3e-3):
    import tensorflow as tf
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), metrics=["accuracy"],
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    model.fit(x, y, epochs=epochs, batch_size=128, validation_data=(x_val, y_val), verbose=2)


def export(model, path):
    from qonnx.converters import from_keras
    from_keras(model, name=model.name, output_path=path)
    print("QONNX model:", path)


def save_test_set(x_test, y_test, out, n=200):
    np.save(os.path.join(out, "test_images.npy"), x_test[:n])
    np.save(os.path.join(out, "test_labels.npy"), y_test[:n])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    x_train, y_train, x_test, y_test = load_mnist()
    model = build_model()
    fit(model, x_train, y_train, x_test, y_test, args.epochs)
    export(model, os.path.join(args.out, "model.onnx"))
    save_test_set(x_test, y_test, args.out)


if __name__ == "__main__":
    main()
