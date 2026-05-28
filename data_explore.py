from collections import Counter
import torchvision
import torch
from torch.utils.data.dataset import Dataset
from PIL import Image
import torchvision.transforms as transforms
from typing import Union, Callable, Iterable
import matplotlib.pyplot as plt

import utils
import datasets


def _count_samples(dataset):
    print("Dataset sample size:", len(dataset))
    labs = [dataset[i][1] for i in range(len(dataset))]
    print(Counter(labs))
    
def _type_shape_info(dataset) -> tuple:
    input, target = dataset[0]
    print("Type of input:", type(input))
    print("Type of target:", type(target))
    _shape_info(input, 'input')
    _shape_info(target, 'target')
        
def _shape_info(item, name):
    def _print_info(item):
        print(f"Dtype of {name}:", item.dtype)
        print(f"Shape of {name}:", item.shape) 
        
    if isinstance(item, torch._C.TensorBase):
        _print_info(item)
    elif isinstance(item, Image.Image):
        _print_info(transforms.ToTensor()(item))
        
        
def get_info(dataset: Union[Callable, Dataset]):
    if isinstance(dataset, Callable):
        dataset = dataset()
    
    assert isinstance(dataset, Dataset)
    _type_shape_info(dataset)
    _count_samples(dataset)

def show_val_dist(arr, bins=50, title='Value Distribution'):
    if isinstance(arr, torch._C.TensorBase):
        arr = arr.numpy()
    if not isinstance(arr, list):
        arr = arr.flatten()

    plt.hist(arr, bins=bins)
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Count")
    plt.show()
    
def compute_mean_std(img_tensor):
    assert img_tensor.ndim == 3
    mean = torch.mean(img_tensor, dim=(1, 2))
    std = torch.std(img_tensor, dim=(1, 2))
    return mean, std

def compute_mean_std_dataset(dataset):
    imgs = torch.stack([transforms.ToTensor()(dataset[i][0]) for i in range(len(dataset))])
    
    mean = torch.mean(imgs, dim=(0, 2, 3))  # (N, C, H, W)
    std = torch.std(imgs, dim=(0, 2, 3))
    return mean, std

    
if __name__ == '__main__':
    cifar_train = torchvision.datasets.CIFAR10(
        './data', download=True, train=True
    )
    # get_info(cifar_train)
    # get_info(torchvision.datasets.CIFAR10(
    #     './data', download=True, train=False
    # ))
    
    seed = torch.load(r'checkpoints\cifar10\resnet_default_randCrop_weakerAug\slight_overfit_train_2026-05-25_21-24-55')['train_test_split_seed']
    train_split = int(len(cifar_train) * 0.9)
    val_split = len(cifar_train) - train_split
    from torch.utils.data import random_split
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(cifar_train, [train_split, val_split])
    get_info(val_set)
    get_info(train_set)
    # train_loader, val_loader = utils.load_train_validation_data(datasets.cifar10_train, utils.build_img_transforms(flatten=False), 10)
    # inputs, _ = next(iter(train_loader))
    # img = next(iter(inputs))
    # print(compute_mean_std(img))
    # show_val_dist(inputs, bins=100)
    # mean_train, std_train = compute_mean_std_dataset(datasets.cifar10_train)
    # mean_test, std_test = compute_mean_std_dataset(datasets.cifar10_test)
    # print(f"Train set mean, std: {mean_train}, {std_train}")
    # print(f"Test set mean, std: {mean_test}, {std_test}")