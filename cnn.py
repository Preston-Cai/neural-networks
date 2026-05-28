import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.optim as optim
from torchinfo import summary
import utils, wrapper

from argparse import ArgumentParser
from pathlib import Path

class CNN_V2(nn.Module):
    def __init__(self, img_channels):
        super().__init__()
        
        self.img_channels = img_channels
        
        # activation
        self.activation = F.relu
        
        # Conv layer 1-4 and max pooling
        # aassume greyscale dataset
        self.conv1a = nn.Conv2d(in_channels=self.img_channels, out_channels=32, kernel_size=3, stride=1, padding=1)  
        self.bn1a = nn.BatchNorm2d(32)
        self.conv1b = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn1b = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2a = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2a = nn.BatchNorm2d(64)
        self.conv2b = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2b = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3a = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn3a = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d(1)
            
        # Linear layers
        self.fc1_insize = 128 * 1 * 1
        self.fc1 = nn.Linear(in_features=self.fc1_insize, out_features=10)
            
    def forward(self, x):
        x = self.activation(self.bn1a(self.conv1a(x)))
        x = self.activation(self.bn1b(self.conv1b(x)))
        x = self.pool1(x)
        x = self.activation(self.bn2a(self.conv2a(x)))
        x = self.activation(self.bn2b(self.conv2b(x)))
        x = self.pool2(x)
        x = self.activation(self.bn3a(self.conv3a(x)))
        x = self.pool3(x)
        x = self.avgpool(x)
        x = x.view(-1, self.fc1_insize)
        x = self.fc1(x)
        return x
    

class CNN(nn.Module):
    def __init__(self, img_channels, batch_norm=True, dropout=True):
        super().__init__()
        
        self.img_channels = img_channels
        
        # activation
        self.activation = F.relu
        
        # Conv layer 1-3 and max pooling
        # aassume greyscale dataset
        self.conv1 = nn.Conv2d(in_channels=self.img_channels, out_channels=16, kernel_size=5, stride=1, padding=2)  
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(32, 64, 5, 1, 2)
        self.pool3 = nn.AdaptiveAvgPool2d(4)
            
        # Linear layers
        self.fc1_insize = 64 * 4 * 4
        self.fc1 = nn.Linear(in_features=self.fc1_insize, out_features=128) 
        self.fc2 = nn.Linear(in_features=128, out_features=10)
        
        self.batch_norm = batch_norm
        if self.batch_norm:
            self.bn1 = nn.BatchNorm2d(16)
            self.bn2 = nn.BatchNorm2d(32)
            self.bn3 = nn.BatchNorm2d(64)
        self.use_dropout = dropout
        self.dropout = nn.Dropout(p=0.3) if self.use_dropout else nn.Identity()
        
    def forward(self, x):
        # x shape: (batch, 1, 28, 28)
        if self.batch_norm:
            x = self.pool1(self.activation(self.bn1(self.conv1(x))))
            x = self.pool2(self.activation(self.bn2(self.conv2(x))))
            x = self.pool3(self.activation(self.bn3(self.conv3(x))))
        else:
            x = self.pool1(self.activation(self.conv1(x)))
            x = self.pool2(self.activation(self.conv2(x)))
            x = self.pool3(self.activation(self.conv3(x)))
        x = x.reshape(-1, self.fc1_insize)
        x = self.activation(self.fc1(x))
        if self.dropout:
            x = self.dropout(x)
        x = self.fc2(x)
        return x
    
    
class CNN_MNIST(nn.Module):
    """CNN architecture used for the MNIST task."""
    def __init__(self, img_channels):
        super().__init__()
        
        self.img_channels = img_channels
        
        # activation
        self.activation = F.relu
        
        # Conv layer 1-3 and max pooling
        # aassume greyscale dataset
        self.conv1 = nn.Conv2d(in_channels=self.img_channels, out_channels=32, kernel_size=5, stride=1, padding=2)  
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        # self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool3 = nn.AdaptiveAvgPool2d(3)
        self.conv4 = nn.Conv2d(128, 256, 5, 1, 2)
        self.pool4 = nn.AdaptiveAvgPool2d(1)
            
        # Linear layers
        self.fc1_insize = 256
        self.fc1 = nn.Linear(in_features=self.fc1_insize, out_features=72) 
        self.fc2 = nn.Linear(in_features=72, out_features=10)
       
    def forward(self, x):
        # x shape: (batch, 1, 28, 28)
        x = self.pool1(self.activation(self.conv1(x)))
        x = self.pool2(self.activation(self.conv2(x)))
        x = self.pool3(self.activation(self.conv3(x)))
        x = self.pool4(self.activation(self.conv4(x)))

        x = x.reshape(-1, self.fc1_insize)
        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        return x
    
    
if __name__ == '__main__':
    print("WARNING: This script may be behind from refactoring. Running may cause an error.")

    DEBUG = False
    if DEBUG:
        pass
    else:
        parser = ArgumentParser(description="Train a CNN.")
        parser.add_argument('-c', '--cont', action='store_true', help='Continue training')
        args = parser.parse_args()
        
        # prepare args
        import datasets
        TRAIN_DATASET = datasets.cifar10_train
        TEST_DATASET = datasets.cifar10_test
        MODEL_INSTANCE = CNN_V2(img_channels=3)
        DATASET_NAME = 'cifar10'
        MODEL_NAME = 'cnn_3-32-32-64-64-128_128-10_continue_momentum0.9_lr0.002'
        CHECKPOINT_PREFIX = 'train'
        
        summary(MODEL_INSTANCE, input_size=(32, 3, 32, 32))
        if args.cont:
            checkpoint_path = Path(r'checkpoints\cifar10\resnet_default\train_2026-05-25_09-58-33')
            wrapper.resume_training(
                checkpoint_path,
                MODEL_INSTANCE,
                TRAIN_DATASET,
                TEST_DATASET,
                model_name=MODEL_NAME,
                dataset_name=DATASET_NAME,
                checkpoint_prefix=CHECKPOINT_PREFIX,
                optim_class=optim.SGD,
                scheduler_class=optim.lr_scheduler.CosineAnnealingLR,
                scheduler_configs=(tuple(), {"T_max": 60, "eta_min": 0.0001}),
                new_optim_class=None,
                new_optim_configs=None,
                new_scheduler_class=None, # optim.lr_scheduler.CosineAnnealingLR,
                new_scheduler_configs=None, # (tuple(), {"T_max": 60, "eta_min": 0.0001}),
                validate=True,
                save=True,
                num_epoch_this_time=30,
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
                checkpoint_prefix=CHECKPOINT_PREFIX,
                criterion_class=nn.CrossEntropyLoss,
                optim_class=optim.SGD,
                optim_configs=(tuple(), {"lr", 0.01}),
                scheduler_class=optim.lr_scheduler.CosineAnnealingLR,
                scheduler_configs=(tuple(), {"T_max": 240, "eta_min": 0.0001}),
                num_epoch_this_time=30,
                validate=True,
                validate_freq=2,
                train_log=True,
                train_log_freq=2,
                save=True,
                batch_size=64,
                dataloader_num_workers=0,
            )
                    
        

