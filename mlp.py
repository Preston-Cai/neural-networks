from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchinfo import summary
from collections import OrderedDict
from pathlib import Path
from argparse import ArgumentParser
import utils

def build_model() -> nn.Sequential:
    insize = 1 * 28 * 28
    hidden_size = 300
    outsize = 10
    activation = nn.ReLU()  
    
    return nn.Sequential(
        OrderedDict([
            ('l1', nn.Linear(insize, hidden_size)),
            ('a1', activation),
            ('l2', nn.Linear(hidden_size, outsize)),
        ])
    )
    
def use_MSE(outputs, targets):
    """Outputs: tensor of one batch of logits.
    Targets: tensor of a batch of correct labels
    """
    probs = nn.Softmax(dim=1)(outputs).float()
    truths = F.one_hot(targets, num_classes=10).float()
    loss = nn.MSELoss(reduction='mean')(probs, truths)
    return loss

if __name__ == '__main__':
    print("WARNING: This script is behind from refactoring. Running can cause an error.")
    
    parser = ArgumentParser()
    parser.add_argument('-c', '--cont', action='store_true', help="Continue training")
    args = parser.parse_args()
    
    import datasets
    test_dataset = datasets.cifar10_test
    train_dataset = datasets.cifar10_train
    checkpoint_path = Path(r"checkpoints\cifar10\linear_3072-512-10\train_2026-05-18_17-33-48")

    if args.cont:
        model, cfg = utils.load_checkpoint(
            checkpoint_path, 
            build_model_func=build_model,
            optim_func=optim.Adam
        )
        train_loader, val_loader = utils.load_train_validation_data(train_dataset, utils.build_img_transforms(), cfg.train_val_split_seed)
        print("Continue training...")
    else:
        model = build_model()
        cfg = utils.TrainConfig()
        train_loader, val_loader = utils.load_train_validation_data(train_dataset, utils.build_img_transforms(), cfg.train_val_split_seed)
        print("Start training from scratch...")
        
    # set config below
    cfg.validate = True
    cfg.validation_dataloader = val_loader
    cfg.validate_freq = 1
    cfg.num_epoch_this_time = 100
    cfg.optim_func = optim.Adam
    cfg.optim_configs = (tuple(), {"weight_decay": 1e-8})
    
    summary(model, (32, 3 * 32 * 32))
    
    utils.train(
        model, 
        train_loader, 
        cfg=cfg, 
        dataset_name='cifar10',
        model_name='linear_3072-512-10', 
        save=True,
    )
    
    test_loader = utils.load_test_data(test_dataset, utils.build_img_transforms())
    acc, loss = utils.evaluate(model, test_loader)
    print(f"Test result: Acc {acc * 100}%, Loss {loss}")