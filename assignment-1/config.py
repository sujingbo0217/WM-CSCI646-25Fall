import os
import torch


num_epoch = 50
batch_size = 256
learning_rate = 0.001

load_checkpoint = False
checkpoint_path = None

# DATA_PATH = "/data/csci646-data"
DATA_PATH = "./data"
assert os.path.exists(DATA_PATH)
CHECKPOINT_PATH = "/data/csci646-data/checkpoints"
OUTPUT_PATH = "./figures"

checkpoint_name = "cnn_cifar10_ddp.pth"
param_json_name = "train_loss_acc_ddp.json"

WORLD_SIZE = torch.cuda.device_count() if torch.cuda.is_available() else 1
# print(f"Using {WORLD_SIZE} GPUs")
