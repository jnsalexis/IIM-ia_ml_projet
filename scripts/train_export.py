"""Entraîne le CNN CIFAR-10 et l'exporte en ONNX (réplique du notebook).

Utilitaire pour régénérer app/cifar10_cnn.onnx hors du notebook.
"""

from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

BATCH_SIZE = 64
EPOCHS = 5
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

train = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transform_train)
test = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform_test)
dl_train = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
dl_test = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False)


class ConvBNReLU(nn.Module):
    def __init__(self, in_c, out_c, k=3, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, padding=p)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class CIFAR10CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNReLU(3, 32), nn.MaxPool2d(2),
            ConvBNReLU(32, 64), nn.MaxPool2d(2),
            ConvBNReLU(64, 128), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    model = CIFAR10CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for X, y in dl_train:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for X, y in dl_test:
                X, y = X.to(device), y.to(device)
                correct += (model(X).argmax(1) == y).sum().item()
                total += y.size(0)
        print(f"epoch {epoch}/{EPOCHS}  test_acc={100 * correct / total:.2f}%", flush=True)

    app_dir = Path("app")
    app_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), app_dir / "cifar10_cnn.pth")

    model.eval()
    dummy = torch.randn(1, 3, 32, 32, device=device)
    torch.onnx.export(
        model, dummy, (app_dir / "cifar10_cnn.onnx").as_posix(),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print("Export ONNX -> app/cifar10_cnn.onnx", flush=True)


if __name__ == "__main__":
    main()
