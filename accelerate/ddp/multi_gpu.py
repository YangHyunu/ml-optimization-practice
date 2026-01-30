"""
Multi GPU (DDP) 학습 예제
- DistributedDataParallel을 사용한 분산 학습
- MNIST + SimpleCNN

실행 방법:
    python multi_gpu.py 20 --batch_size 64
    python multi_gpu.py 20 --batch_size 64 --gpus 0 1  # 특정 GPU 지정
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import time
import matplotlib.pyplot as plt
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
import os
import torch.nn as nn
from torchvision import datasets, transforms
from tabulate import tabulate


def load_train_objs():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = datasets.MNIST(
        root="./data",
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


def ddp_setup(rank, world_size, gpu_list):
    """
    DDP 환경 초기화

    Args:
        rank: 프로세스 고유 ID
        world_size: 전체 프로세스 수
        gpu_list: 사용할 GPU ID 리스트
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # rank에 해당하는 GPU 설정
    torch.cuda.set_device(gpu_list[rank])

    init_process_group(backend="nccl", rank=rank, world_size=world_size)


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        optimizer: torch.optim.Optimizer,
        gpu_id: int,
        gpu_list: list,
    ) -> None:
        self.gpu_id = gpu_id
        self.gpu_list = gpu_list
        self.model = model.to(gpu_id)
        self.train_data = train_data
        self.optimizer = optimizer
        self.model = DDP(model, device_ids=[gpu_id])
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
        self.train_data.sampler.set_epoch(epoch)  # 매 epoch마다 셔플
        for source, targets in self.train_data:
            source = source.to(self.gpu_id)
            targets = targets.to(self.gpu_id)
            loss = self._run_batch(source, targets)
            epoch_loss += loss
        avg_loss = epoch_loss / len(self.train_data)
        self.train_losses.append(avg_loss)
        print(f"[GPU{self.gpu_id}] Epoch {epoch+1}/{max_epochs}, Loss: {avg_loss:.4f}")

    def train(self, max_epochs: int):
        start_time = time.time()
        for epoch in range(max_epochs):
            self._run_epoch(epoch, max_epochs)
        end_time = time.time()
        training_time = end_time - start_time

        # 모든 GPU의 학습 시간 수집
        train_time_tensor = torch.tensor([training_time], device=self.gpu_id)
        world_size = torch.distributed.get_world_size()
        all_training_times = [torch.zeros(1, device=self.gpu_id) for _ in range(world_size)]
        torch.distributed.all_gather(all_training_times, train_time_tensor)

        # 첫 번째 GPU에서만 결과 출력
        if self.gpu_id == self.gpu_list[0]:
            gpu_ids = [f"GPU{gpu}" for gpu in self.gpu_list]
            training_times = [t.item() for t in all_training_times]
            average_time = sum(training_times) / world_size

            table_simple = [["GPU", "Training Time (s)"]]
            for gpu, time_val in zip(gpu_ids, training_times):
                table_simple.append([gpu, f"{time_val:.2f}"])
            table_simple.append(["Training Average Time", f"{average_time:.2f} seconds."])

            print(f"\n학습이 완료되었습니다. \n{world_size}개의 GPU를 사용하여 학습 시간에 평균 {average_time:.2f}초가 소요되었습니다.")
            print("\n" + tabulate(table_simple, headers="firstrow", tablefmt="grid"))

            self.plot_loss()

    def plot_loss(self):
        if self.gpu_id == self.gpu_list[0]:
            plt.plot(self.train_losses, label="Train Loss (Multi GPU)")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.savefig('multi_gpu.png')


def prepare_dataloader(dataset: Dataset, batch_size: int):
    """DistributedSampler로 각 GPU에 중복된 데이터가 들어가지 않도록 함"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True if torch.cuda.is_available() else False,
        shuffle=False,
        sampler=DistributedSampler(dataset)
    )


def main(rank, world_size, total_epochs, batch_size, selected_gpus):
    actual_gpu_id = selected_gpus[rank]
    ddp_setup(rank, world_size, selected_gpus)
    dataset, model, optimizer = load_train_objs()
    train_data = prepare_dataloader(dataset, batch_size)
    trainer = Trainer(model, train_data, optimizer, actual_gpu_id, selected_gpus)
    trainer.train(total_epochs)
    destroy_process_group()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Simple Distributed Training Job')
    parser.add_argument('total_epochs', type=int, help='Total epochs to train the model')
    parser.add_argument('--batch_size', default=32, type=int, help='Input batch size on each device (default: 32)')
    parser.add_argument('--gpus', nargs='+', type=int, default=None,
                        help='Specific GPU IDs to use. If not specified, uses all available GPUs.')
    args = parser.parse_args()

    if args.gpus is not None:
        available_gpus = torch.cuda.device_count()
        for gpu in args.gpus:
            if gpu >= available_gpus:
                raise ValueError(f"GPU {gpu} is not available. Only {available_gpus} GPUs are present.")
        world_size = len(args.gpus)
        gpu_list = args.gpus
    else:
        gpu_list = list(range(torch.cuda.device_count()))
        world_size = len(gpu_list)

    if world_size < 1:
        raise ValueError("No GPUs are available.")

    # multiprocessing spawn
    mp.spawn(
        main,
        args=(world_size, args.total_epochs, args.batch_size, gpu_list),
        nprocs=world_size,
        join=True
    )
