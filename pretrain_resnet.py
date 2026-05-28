import torchvision.models as models
from torchinfo import summary
import torch
import torch.optim as optim
import torch.nn as nn
from pathlib import Path
from argparse import ArgumentParser
import utils, wrapper

def prepare_pretrained_resnet(freeze_layers=False, numclasses=10) -> models.ResNet:
    
    model = models.resnet18(
        weights=models.ResNet18_Weights,
    )
    
    model.fc = nn.Linear(model.fc.in_features, numclasses)
    
    if freeze_layers:
        for param in model.parameters():
            param.requires_grad = False
        
    for param in model.fc.parameters():
        param.requires_grad = True

    return model

def pretrained_info(weights=models.ResNet18_Weights):
    print(weights.IMAGENET1K_V1.__dict__)

if __name__ == '__main__':
    
    parser = ArgumentParser(description="Finetune a ResNet.")
    parser.add_argument('-c', '--cont', action='store_true', help='Continue training')
    parser.add_argument('-d', '--debug', action='store_true', help='Run debug code')
    args = parser.parse_args()
    
    if args.debug:
        wrapper.log_info(r'checkpoints\cifar10\pretrained_resnet18_default\unfreeze_continue_2026-05-28_16-50-44')
        # pretrained_info()
    else: 
        # prepare args
        import datasets
        TRAIN_DATASET = datasets.cifar10_train
        TEST_DATASET = datasets.cifar10_test
        MODEL_INSTANCE = prepare_pretrained_resnet(freeze_layers=False, numclasses=10)
        CRITERION_CLASS = nn.CrossEntropyLoss
        DATASET_NAME = 'cifar10'
        MODEL_NAME = 'pretrained_resnet18_default'
        CHECKPOINT_PREFIX = 'unfreeze_continue'
        
        summary(MODEL_INSTANCE, input_size=(64, 3, 224, 224))
        if args.cont:
            checkpoint_path = Path(
                r'checkpoints\cifar10\pretrained_resnet18_default\unfreeze_9epochs_2026-05-28_09-31-28'
            )
            wrapper.resume_training(
                checkpoint_path,
                MODEL_INSTANCE,
                TRAIN_DATASET,
                TEST_DATASET,
                model_name=MODEL_NAME,
                dataset_name=DATASET_NAME,
                checkpoint_prefix=CHECKPOINT_PREFIX,
                optim_class=None, # optim.SGD,
                scheduler_class=None, # optim.lr_scheduler.CosineAnnealingLR,
                scheduler_configs=None, # (tuple(), {"T_max": 90, "eta_min": 0.0005}),
                new_optim_class=optim.SGD,
                new_optim_configs=(tuple(), {"lr": 0.001, "momentum": 0.9, "weight_decay": 1e-4}),
                new_scheduler_class=optim.lr_scheduler.CosineAnnealingLR,
                new_scheduler_configs=(tuple(), {"T_max": 30, "eta_min": 0.0005}),
                validate=True,
                save=True,
                num_epoch_this_time=20,
                validate_freq=2,
                train_log=True,
                train_log_freq=2,
                batch_size=64,
                dataloader_num_workers=0,
            )
        else:
            wrapper.start_training(
                MODEL_INSTANCE,
                TRAIN_DATASET,
                TEST_DATASET,
                DATASET_NAME,
                MODEL_NAME,
                CHECKPOINT_PREFIX,
                criterion_class=CRITERION_CLASS,
                optim_class=optim.SGD,
                optim_configs=(tuple(), {"lr": 0.01, "momentum": 0.9, "weight_decay": 1e-4}),
                scheduler_class=optim.lr_scheduler.CosineAnnealingLR,
                scheduler_configs=(tuple(), {"T_max": 120, "eta_min": 0.0005}),
                num_epoch_this_time=30,
                validate=True,
                validate_freq=2,
                train_log=True,
                train_log_freq=2,
                save=True,
                batch_size=64,
                dataloader_num_workers=0,
            )        
        
    