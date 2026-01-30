"""
Single GPU 학습 예제
- DDP와 비교하기 위한 baseline
- MNIST + SimpleCNN

실행 방법:
    python single_gpu.py 20 --batch_size 64
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import time
import matplotlib.pyplot as plt
import torch.nn as nn
from torchvision import datasets, transforms


def load_train_objs():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    model = SimpleCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    return train_set, model, optimizer


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [batch_size, 32, 14, 14]
        x = self.pool(F.relu(self.conv2(x)))  # [batch_size, 64, 7, 7]
        x = x.view(-1, 64 * 7 * 7)            # Flatten
        x = F.relu(self.fc1(x))               # [batch_size, 128]
        x = self.fc2(x)                       # [batch_size, 10]
        return x


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        optimizer: torch.optim.Optimizer,
        gpu_id: int,
    ) -> None:
        self.gpu_id = gpu_id
        self.model = model.to(gpu_id)
        self.train_data = train_data
        self.optimizer = optimizer
        self.train_losses = []

    def _run_batch(self, source, targets):
        self.optimizer.zero_grad()
        output = self.model(source)
        loss = F.cross_entropy(output, targets)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def _run_epoch(self, epoch, max_epochs):
        epoch_loss = 0.0
        for source, targets in self.train_data:
            source = source.to(self.gpu_id)
            targets = targets.to(self.gpu_id)
            loss = self._run_batch(source, targets)
            epoch_loss += loss
        avg_loss = epoch_loss / len(self.train_data)
        self.train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{max_epochs}, Loss: {avg_loss:.4f}")

    def train(self, max_epochs: int):
        start_time = time.time()
        for epoch in range(max_epochs):
            self._run_epoch(epoch, max_epochs)
        end_time = time.time()
        print(f"학습이 완료되었습니다. \n학습 시간에 {end_time - start_time:.2f}초가 소요되었습니다.")

    def plot_loss(self):
        plt.plot(self.train_losses, label="Train Loss (Single GPU)")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig('single_gpu.png')


def prepare_dataloader(dataset: Dataset, batch_size: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True if torch.cuda.is_available() else False,
        shuffle=True
    )


def main(device, total_epochs, batch_size):
    dataset, model, optimizer = load_train_objs()
    train_data = prepare_dataloader(dataset, batch_size)
    trainer = Trainer(model, train_data, optimizer, device)
    trainer.train(total_epochs)
    trainer.plot_loss()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Simple distributed training job')
    parser.add_argument('total_epochs', type=int, help='Total epochs to train the model')
    parser.add_argument('--batch_size', default=32, type=int, help='Input batch size on each device (default: 32)')
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"학습에 {device}를 사용하고 있습니다.")
    main(device, args.total_epochs, args.batch_size)
