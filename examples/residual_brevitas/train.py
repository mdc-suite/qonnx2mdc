"""Train a small depthwise-separable residual CNN on MNIST with Brevitas and export it to QONNX.

    python train.py [--epochs 3] [--out .]

The network has the building blocks of mobile CNNs: a 3x3 stem, a residual block (depthwise 3x3, pointwise
1x1, Add), two stride-2 depthwise-separable blocks, global average pooling and a linear classifier. Weights and
activations are 8-bit with power-of-two scales (Brevitas fixed-point quantizers), so every tensor maps exactly
onto an ap_fixed type.

Writes model.onnx, test_images.npy (200 MNIST test images, NCHW) and test_labels.npy.
Needs PyTorch, torchvision and Brevitas.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.quant import Int8ActPerTensorFixedPoint, Int8WeightPerTensorFixedPoint, Uint8ActPerTensorFixedPointMaxInit


def conv(c_in, c_out, k, stride=1, groups=1):
    return nn.Sequential(
        qnn.QuantConv2d(c_in, c_out, k, stride=stride, padding=k // 2, groups=groups, bias=False,
                        weight_quant=Int8WeightPerTensorFixedPoint),
        nn.BatchNorm2d(c_out))


def relu():
    return qnn.QuantReLU(act_quant=Uint8ActPerTensorFixedPointMaxInit, max_val=6.0)


def linear():
    return qnn.QuantIdentity(act_quant=Int8ActPerTensorFixedPoint)


class ResidualCNN(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.input_quant = linear()
        self.stem = nn.Sequential(conv(1, 16, 3), relu())
        # residual block: depthwise 3x3 -> pointwise 1x1, added to its input
        self.block1 = nn.Sequential(conv(16, 16, 3, groups=16), relu(), conv(16, 16, 1), linear())
        self.add_quant = linear()
        # two stride-2 depthwise-separable blocks: 28x28 -> 14x14 -> 7x7
        self.block2 = nn.Sequential(conv(16, 16, 3, stride=2, groups=16), relu(), conv(16, 32, 1), relu(),
                                    conv(32, 32, 3, stride=2, groups=32), relu(), conv(32, 64, 1), relu())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pool_quant = linear()
        self.classifier = qnn.QuantLinear(64, classes, bias=True, weight_quant=Int8WeightPerTensorFixedPoint)

    def forward(self, x):
        x = self.stem(self.input_quant(x))
        x = self.add_quant(x + self.block1(x))
        x = self.pool_quant(self.pool(self.block2(x)))
        return self.classifier(x.flatten(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from torchvision import datasets, transforms
    data = os.path.join(args.out, "data")
    train = datasets.MNIST(data, train=True, download=True, transform=transforms.ToTensor())
    test = datasets.MNIST(data, train=False, download=True, transform=transforms.ToTensor())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = ResidualCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(args.epochs):
        model.train()
        for x, y in torch.utils.data.DataLoader(train, batch_size=128, shuffle=True):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            correct = sum((model(x.to(device)).argmax(1).cpu() == y).sum().item()
                          for x, y in torch.utils.data.DataLoader(test, batch_size=1000))
        print(f"epoch {epoch + 1}: test accuracy {correct / len(test):.2%}")

    model = model.cpu().eval()
    from brevitas.export import export_qonnx
    path = os.path.join(args.out, "model.onnx")
    export_qonnx(model, torch.zeros(1, 1, 28, 28), export_path=path)
    print("QONNX model:", path)
    x, y = next(iter(torch.utils.data.DataLoader(test, batch_size=200)))
    np.save(os.path.join(args.out, "test_images.npy"), x.numpy())
    np.save(os.path.join(args.out, "test_labels.npy"), y.numpy())


if __name__ == "__main__":
    main()
