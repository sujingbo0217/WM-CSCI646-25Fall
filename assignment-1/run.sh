#!/bin/bash
python main.py -dataset CIFAR10 -model CNN -num_classes 10 -num_epoch 50 -batch_size 32 -lr 0.001 -checkpoint cnn_cifar10.pth -param_json train_loss_acc_cifar10_cnn.json -fig results_cifar10_cnn.pdf | tee -a logs/outputs_cifar10_cnn.log

python main.py -dataset CIFAR100 -model CNN -num_classes 100 -num_epoch 50 -batch_size 400 -lr 0.001 -checkpoint cnn_cifar100.pth -param_json train_loss_acc_cifar100_cnn.json -fig results_cifar100_cnn.pdf | tee -a logs/outputs_cifar100_cnn.log

python main.py -dataset CIFAR100 -model ResNet -num_classes 100 -num_epoch 50 -batch_size 400 -lr 0.001 -checkpoint resnet_cifar100.pth -param_json train_loss_acc_cifar100_resnet.json -fig results_cifar100_resnet.pdf | tee -a logs/outputs_cifar100_resnet.log

python main.py -dataset CIFAR100 -model ResNet18 -num_classes 100 -num_epoch 50 -batch_size 400 -lr 0.001 -checkpoint resnet18_cifar100.pth -param_json train_loss_acc_cifar100_resnet18.json -fig results_cifar100_resnet18.pdf | tee logs/outputs_cifar100_resnet18.log

# python main.py -dataset CIFAR100 -model ResNet34 -num_classes 100 -num_epoch 100 -batch_size 32 -lr 0.001 -checkpoint resnet34_cifar100.pth -param_json train_loss_acc_cifar100_resnet34.json -fig results_cifar100_resnet34.pdf | tee logs/outputs_cifar100_resnet34.log

python main.py -dataset CIFAR100 -model ResNet50 -num_classes 100 -num_epoch 50 -batch_size 400 -lr 0.001 -checkpoint resnet50_cifar100.pth -param_json train_loss_acc_cifar100_resnet50.json -fig results_cifar100_resnet50.pdf | tee logs/outputs_cifar100_resnet50.log
