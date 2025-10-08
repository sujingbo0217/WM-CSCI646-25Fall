import argparse

import torch
import torch.multiprocessing as mp

from config import *
from utils import *
from train import *


use_cuda = torch.cuda.is_available()  # if have gpu or cpu
if use_cuda:
    torch.cuda.manual_seed(42)


parser = argparse.ArgumentParser(description="Image Classifier")
parser.add_argument("-dataset", dest="dataset", type=str, )
parser.add_argument("-model", dest="model", type=str, default="CNN")
parser.add_argument("-num_classes", dest="num_classes", type=int, default=10)
parser.add_argument("-num_epoch", dest="num_epoch", type=int, default=num_epoch)
parser.add_argument("-batch_size", dest="batch_size", type=int, default=batch_size)
parser.add_argument("-lr", dest="lr", type=float, default=learning_rate)
parser.add_argument("-checkpoint", dest="checkpoint", type=str, default=checkpoint_name)
parser.add_argument("-param_json", dest="param_json", type=str, default=param_json_name)
parser.add_argument("-fig", dest="figure", type=str, )

args = parser.parse_args()


if __name__ == "__main__":
    """
    rank: within the process group, each process is identified by its rank, from 0 to K-1
    world size: the number of processes in the group i.e. gpu number K
    """
    # train(
    #         dataset=args.dataset, model_use=args.model, num_classes=args.num_classes, epochs=args.num_epoch, 
    #         batch_size=args.batch_size, lr=args.lr, checkpoint=args.checkpoint, param_json=args.param_json, figure=args.figure)
    
    if args.model == "CNN":
        print(f"Training on CNN...")
        train(
            dataset=args.dataset, model_use=args.model, num_classes=args.num_classes, epochs=args.num_epoch, 
            batch_size=args.batch_size, lr=args.lr, checkpoint=args.checkpoint, param_json=args.param_json, figure=args.figure)
    else:
        # Use DDP
        mp.spawn(train_ddp, args=(WORLD_SIZE, args.dataset, args.model, args.num_classes, args.num_epoch, args.batch_size, 
                                  args.lr, args.checkpoint, args.param_json, args.figure), nprocs=WORLD_SIZE, join=True)
