import torch.optim as optim
import torch.nn as nn
import torch
import torchvision.transforms as transforms
import utils
import resnet, pretrain_resnet
import datasets
path = r'checkpoints\cifar10\pretrained_resnet18_default\final_unfreeze_18epochs_2026-05-28_16-50-44'
model, cfg = utils.load_checkpoint(path,  pretrain_resnet.prepare_pretrained_resnet())
print(
    utils.ImageDatasetPrep(datasets.cifar10_train, datasets.cifar10_test, cfg.train_val_split_seed)
        .get_trainset_stats()
)