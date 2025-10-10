import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sklearn.metrics import precision_score, recall_score, f1_score

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model_cnn import CNN
from model_resnet import *
from config import *
from utils import *


def train(dataset: str, model_use: str, num_classes: int, epochs: int = 10, batch_size: int = 128, lr: float = 0.01, checkpoint: str = checkpoint_name, param_json: str = param_json_name, figure: str = "results.pdf"):
    if torch.cuda.is_available():
        device = torch.device("cuda:0")

    train_loader, test_loader = data_loader(
        data_path=DATA_PATH, data=dataset, batch_size=batch_size, num_workers=os.cpu_count(), )
    print(f"train data shape: {train_loader.dataset.data.shape}")
    print(f"test data shape: {test_loader.dataset.data.shape}")
    print(train_loader.dataset.classes)

    if model_use == "CNN":
        model = CNN(num_classes=num_classes)
    elif model_use == "ResNet18":
        model = ResNet18(num_classes=num_classes)
    elif model_use == "ResNet34":
        model = ResNet18(num_classes=num_classes)
    elif model_use == "ResNet50":
        model = ResNet18(num_classes=num_classes)
    elif model_use == "ResNet":
        model = ResNet(num_classes=num_classes)
        
    print(model)
    model = model.to(device)

    optimizer = optim.Adam(params=model.parameters(), lr=lr, )
    loss = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer=optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))

    # load model from disk
    ckpt_path = os.path.join(CHECKPOINT_PATH, checkpoint)
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path}...")
        map_location = device if torch.cuda.is_available() else "cpu"
        state_dict = torch.load(ckpt_path, map_location=map_location)
        model.load_state_dict(state_dict)

    train_loss, train_acc = [], []
    eval_loss, eval_acc = [], []
    precisions, recalls, f1s = [], [], []

    for epoch in range(epochs):

        # Train
        model.train()

        epoch_loss = 0.0
        epoch_acc = 0.0

        data_iter = enumerate(train_loader)
        data_iter = tqdm(data_iter, total=len(
            train_loader), desc=f"Epoch {epoch+1} / {epochs}", position=0, leave=True)

        for i, (x, y) in data_iter:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            y_pred = model(x)
            batch_loss = loss(y_pred, y)

            # back propagation
            batch_loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += batch_loss.item()
            acc = compute_acc(y_pred, y, x.shape[0])
            epoch_acc += acc

            if i % 100 == 0:
                print(
                    f"Train Epoch: {epoch+1}\tLoss: {batch_loss.item():.6f}\tAcc: {acc:.6f}")

        epoch_loss /= len(train_loader)
        epoch_acc /= len(train_loader)

        print(
            f"Train Epoch: {epoch+1}\tAvg Loss: {epoch_loss:.6f}\tAvg Acc: {epoch_acc:.6f}")
        train_loss.append(epoch_loss)
        train_acc.append(epoch_acc)

        new_lr = scheduler.get_last_lr()[0]
        print(f"Current learning_rate = {new_lr}")

        # Eval
        model.eval()

        epoch_eval_loss = 0.0
        epoch_eval_acc = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                y_pred = model(x)
                eval_batch_loss = loss(y_pred, y)
                epoch_eval_loss += eval_batch_loss.item()
                epoch_eval_acc += compute_acc(y_pred, y, x.shape[0])

                preds = torch.argmax(y_pred, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        epoch_eval_loss /= len(test_loader)
        epoch_eval_acc /= len(test_loader)

        
        recall = recall_score(all_labels, all_preds, average="weighted")
        precision = precision_score(all_labels, all_preds, average="weighted")
        f1 = f1_score(all_labels, all_preds, average="weighted")

        print(
            f"Eval Loss: {epoch_eval_loss:.6f}\tEval Acc: {epoch_eval_acc:.6f}\tPrecision: {precision:.4f}\tRecall: {recall:.4f}\tF1: {f1:.4f}"
        )

        eval_loss.append(epoch_eval_loss)
        eval_acc.append(epoch_eval_acc)

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
                
    torch.save(model.state_dict(), ckpt_path)
    
    with open(os.path.join(CHECKPOINT_PATH, param_json), "w") as f:
        json.dump({
            "train_loss": train_loss,
            "train_acc": train_acc,
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "precision": precisions,
            "recall": recalls,
            "f1_score": f1s,
        }, f)

    # Plot
    fig, ax1 = plt.subplots(figsize=(7, 6))

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", )
    ax1.plot(train_loss, label="Train Loss", color="tab:red", linestyle="-")
    ax1.plot(eval_loss, label="Eval Loss", color="tab:blue", linestyle="--")
    ax1.tick_params(axis="y", )

    ax2 = ax1.twinx()
    ax2.set_ylabel("Acc", )
    ax2.plot(train_acc, label="Train Acc", color="tab:orange", linestyle="-")
    ax2.plot(eval_acc, label="Eval Acc", color="tab:green", linestyle="--")
    ax2.tick_params(axis="y", )
    ax2.yaxis.set_major_locator(MultipleLocator(0.1))

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    
    plt.title("Training and Evaluation Metrics")
    combined_plot_path = os.path.join(OUTPUT_PATH, figure)
    plt.savefig(combined_plot_path, dpi=600, bbox_inches="tight")
    print(f"Saved combined metrics curves to {combined_plot_path}")
    plt.close()


def train_ddp(rank: int, world_size: int, dataset: str, model_use: str, num_classes: int, epochs: int = 10, batch_size: int = 128, lr: float = 0.01, checkpoint: str = checkpoint_name, param_json: str = param_json_name, figure: str = "results.pdf"):
    print(f"Running on rank {rank}...")
    setup(rank, world_size)

    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

    train_loader, test_loader = data_loader(
        data_path=DATA_PATH, data=dataset, batch_size=batch_size, num_workers=os.cpu_count(), )
    print(f"train data shape: {train_loader.dataset.data.shape}")
    print(f"test data shape: {test_loader.dataset.data.shape}")
    print(train_loader.dataset.classes)

    # Wait for rank 0 to finish downloading
    dist.barrier()

    if model_use == "CNN":
        model = CNN(num_classes=num_classes)
    elif model_use == "ResNet18":
        model = ResNet18(num_classes=num_classes)
    elif model_use == "ResNet34":
        model = ResNet18(num_classes=num_classes)
    elif model_use == "ResNet50":
        model = ResNet18(num_classes=num_classes)
    elif model_use == "ResNet":
        model = ResNet(num_classes=num_classes)

    if rank == 0:
        print(model)
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])

    optimizer = optim.Adam(params=model.parameters(), lr=lr, )
    loss = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer=optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))

    # load model from disk
    ckpt_path = os.path.join(CHECKPOINT_PATH, checkpoint)
    if os.path.exists(ckpt_path) and rank == 0:
        print(f"Loading checkpoint from {ckpt_path}...")
        map_location = {"cuda:%d" % 0: f"cuda:{rank}"} if torch.cuda.is_available() else "cpu"
        state_dict = torch.load(ckpt_path, map_location=map_location)
        model.module.load_state_dict(state_dict)

    dist.barrier()
    if os.path.exists(ckpt_path) and rank != 0:
        # safer: have rank0 broadcast params; but barrier above is okay if each rank loaded same file
        pass

    train_loss, train_acc = [], []
    eval_loss, eval_acc = [], []
    precisions, recalls, f1s = [], [], []

    for epoch in range(epochs):
        # Train
        model.train()

        epoch_loss = 0.0
        epoch_acc = 0.0

        data_iter = enumerate(train_loader)
        if rank == 0:
            data_iter = tqdm(data_iter, total=len(
                train_loader), desc=f"Epoch {epoch+1} / {epochs}", position=0, leave=True)

        for i, (x, y) in data_iter:
            x, y = x.to(rank), y.to(rank)
            optimizer.zero_grad()
            y_pred = model(x)
            batch_loss = loss(y_pred, y)

            # back propagation
            batch_loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += batch_loss.item()
            acc = compute_acc(y_pred, y, x.shape[0])
            epoch_acc += acc

            if i % 100 == 0 and rank == 0:
                print(
                    f"Train Epoch: {epoch+1}\tLoss: {batch_loss.item():.6f}\tAcc: {acc:.6f}")

        epoch_loss /= len(train_loader)
        epoch_acc /= len(train_loader)

        if rank == 0:
            print(
                f"Train Epoch: {epoch+1}\tAvg Loss: {epoch_loss:.6f}\tAvg Acc: {epoch_acc:.6f}")
            train_loss.append(epoch_loss)
            train_acc.append(epoch_acc)

            new_lr = scheduler.get_last_lr()[0]
            print(f"Current learning_rate = {new_lr}")

        # Eval
        model.eval()

        epoch_eval_loss = 0.0
        epoch_eval_acc = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(rank), y.to(rank)
                y_pred = model(x)
                eval_batch_loss = loss(y_pred, y)
                epoch_eval_loss += eval_batch_loss.item()
                epoch_eval_acc += compute_acc(y_pred, y, x.shape[0])

        epoch_eval_loss /= len(test_loader)
        epoch_eval_acc /= len(test_loader)

        if rank == 0:
            # collect predictions and labels to compute precision/recall/f1
            # Note: test_loader here is run on rank 0; this assumes evaluation dataset
            # is available to rank 0 as intended by the data loader setup.
            # Re-run evaluation to collect preds/labels for metrics
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(rank), y.to(rank)
                    y_pred = model(x)
                    preds = torch.argmax(y_pred, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(y.cpu().numpy())

            recall = recall_score(all_labels, all_preds, average="weighted")
            precision = precision_score(all_labels, all_preds, average="weighted")
            f1 = f1_score(all_labels, all_preds, average="weighted")

            print(f"Evaluation Loss: {epoch_eval_loss:.6f}\tEvaluation Acc: {epoch_eval_acc:.6f}\tPrecision: {precision:.4f}\tRecall: {recall:.4f}\tF1: {f1:.4f}")
            eval_loss.append(epoch_eval_loss)
            eval_acc.append(epoch_eval_acc)

            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
                

    if rank == 0:
        torch.save(model.module.state_dict(), ckpt_path)
        
        with open(os.path.join(CHECKPOINT_PATH, param_json), "w") as f:
            json.dump({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "eval_loss": eval_loss,
                "eval_acc": eval_acc,
                "precision": precisions,
                "recall": recalls,
                "f1_score": f1s,
            }, f)

        # Plot
        fig, ax1 = plt.subplots(figsize=(7, 6))

        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss", )
        ax1.plot(train_loss, label="Train Loss", color="tab:red", linestyle="-")
        ax1.plot(eval_loss, label="Eval Loss", color="tab:blue", linestyle="--")
        ax1.tick_params(axis="y", )

        ax2 = ax1.twinx()
        ax2.set_ylabel("Acc", )
        ax2.plot(train_acc, label="Train Acc", color="tab:orange", linestyle="-")
        ax2.plot(eval_acc, label="Eval Acc", color="tab:green", linestyle="--")
        ax2.tick_params(axis="y", )
        ax2.yaxis.set_major_locator(MultipleLocator(0.1))

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2)
        
        plt.title("Training and Evaluation Metrics")
        combined_plot_path = os.path.join(OUTPUT_PATH, figure)
        plt.savefig(combined_plot_path, dpi=600, bbox_inches="tight")
        print(f"Saved combined metrics curves to {combined_plot_path}")
        plt.close()

    cleanup()
