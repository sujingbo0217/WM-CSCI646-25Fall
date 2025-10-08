import os
import numpy as np
# from torch.utils.data import DistributedSampler
import torchvision
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch
import torch.distributed as dist


def data_transform(mean, std):
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean, std, inplace=True)
    ])


def test_transform(mean, std):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def data_loader(data_path: str, data: str, batch_size: int = 128, num_workers: int = os.cpu_count(), ):
    if data == "CIFAR10":
        train_data = torchvision.datasets.CIFAR10(
            root=data_path, train=True, download=True, )
    elif data == "CIFAR100":
        train_data = torchvision.datasets.CIFAR100(
            root=data_path, train=True, download=True, )

    x = np.concatenate([np.asarray(train_data[i][0]) for i in range(len(train_data))])
    mean = np.mean(x, axis=(0, 1)) / 255.
    std = np.std(x, axis=(0, 1)) / 255.
    mean = mean.tolist()
    std = std.tolist()

    if data == "CIFAR10":
        train_data = torchvision.datasets.CIFAR10(
            root=data_path, train=True, download=True, transform=data_transform(mean, std), )
        test_data = torchvision.datasets.CIFAR10(
            root=data_path, train=False, download=True, transform=test_transform(mean, std), )
    elif data == "CIFAR100":
        train_data = torchvision.datasets.CIFAR100(
            root=data_path, train=True, download=True, transform=data_transform(mean, std), )
        test_data = torchvision.datasets.CIFAR100(
            root=data_path, train=False, download=True, transform=test_transform(mean, std), )

    # train_sampler = DistributedSampler(
    #     train_data,
    #     num_replicas=num_samples,
    #     rank=rank,
    #     shuffle=True,
    #     drop_last=False,
    # )
    # test_sampler = DistributedSampler(
    #     test_data,
    #     num_replicas=num_samples,
    #     rank=rank,
    #     shuffle=False,
    #     drop_last=False,
    # )

    train_loader = DataLoader(
        dataset=train_data,
        batch_size=batch_size,
        # sampler=train_sampler,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        dataset=test_data,
        batch_size=batch_size,
        # sampler=test_sampler,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, test_loader


def compute_acc(y_pred, y_label, y_batch):
    correct = (y_pred.argmax(dim=1) == y_label).float().sum().item()
    acc_y = correct / y_batch
    return acc_y


def setup(rank, world_size):
    torch.cuda.set_device(rank)

    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    # os.environ['CUDA_LAUNCH_BLOCKING']="1"
    # os.environ['TORCH_USE_CUDA_DSA'] = "1"

    # We want to be able to train our model on an `accelerator <https://pytorch.org/docs/stable/torch.html#accelerators>`__
    # such as CUDA, MPS, MTIA, or XPU.
    acc = torch.accelerator.current_accelerator()
    backend = torch.distributed.get_default_backend_for_device(acc)

    # initialize the process group
    dist.init_process_group(backend, rank=rank, world_size=world_size, )


def cleanup():
    dist.destroy_process_group()
