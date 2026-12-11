"""Train two MNIST CNNs that differ in one layer, for one reconfigurable MDC accelerator.

    python train.py [--epochs 2] [--out .]

Network A is the CNN of ../mnist_qkeras (8-bit weights). Network B takes A's weights, moves the second Conv
to 4-bit weights, and fine-tunes only that layer, the others frozen. The layers B shares with A keep the same
weights and precision, so qonnx2mdc writes identical actors for them, and MDC can map both networks onto one
datapath that uses those actors for both.

Writes model_a.onnx, model_b.onnx, test_images.npy and test_labels.npy.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mnist_qkeras"))
from train import build_model, export, fit, load_mnist, save_test_set  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    x_train, y_train, x_test, y_test = load_mnist()

    a = build_model(conv_bits=(8, 8))
    fit(a, x_train, y_train, x_test, y_test, args.epochs)

    b = build_model(conv_bits=(8, 4))
    b.set_weights(a.get_weights())
    for layer in b.layers:
        layer.trainable = layer.name == "conv1"
    fit(b, x_train, y_train, x_test, y_test, 1)

    export(a, os.path.join(args.out, "model_a.onnx"))
    export(b, os.path.join(args.out, "model_b.onnx"))
    save_test_set(x_test, y_test, args.out)


if __name__ == "__main__":
    main()
