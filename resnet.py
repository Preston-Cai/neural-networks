import torch.nn as nn
import torch.optim as optim
from torchinfo import summary
import utils, wrapper

from argparse import ArgumentParser
from pathlib import Path

class ResidualBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU()
        self.downsample = downsample

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample:
            x = self.downsample(x)
        out += x
        return self.relu(out)
    

class ResNet(nn.Module):
    def __init__(self, layer_specs: list[int] = None, num_classes=10):
        super().__init__()
        
        self.curr_channels = 3
        block = ResidualBlock
        
        if not layer_specs:
            layer_specs = [1, 2, 2, 1]
        
        self.layer0 = self._make_layer(block, 32, layer_specs[0], stride=2)
        self.layer1 = self._make_layer(block, 64, layer_specs[1], stride=2)
        self.layer2 = self._make_layer(block, 128, layer_specs[2], stride=2)
        self.layer3 = self._make_layer(block, 256, layer_specs[3], stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(self.curr_channels, num_classes)
        
    def _make_layer(self, block: ResidualBlock, channels, num_blocks, stride):
        downsample = None
        if self.curr_channels != channels or stride != 1:
            downsample = nn.Sequential(
                nn.Conv2d(self.curr_channels, channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(channels),
            )
        blocks = [block(self.curr_channels, channels, stride=stride, downsample=downsample)]
        self.curr_channels = channels
        for _ in range(1, num_blocks):
            blocks.append(block(self.curr_channels, channels))
        return nn.Sequential(*blocks)
    
    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x
    
    
if __name__ == '__main__':
    
    parser = ArgumentParser(description="Train a ResNet.")
    parser.add_argument('-c', '--cont', action='store_true', help='Continue training')
    parser.add_argument('-d', '--debug', action='store_true', help='Run debug code')
    args = parser.parse_args()
    
    if args.debug:
        wrapper.log_info(r'checkpoints\cifar10\resnet_fixedValsetNormalization\final_val_acc_closeTo90_2026-05-26_20-06-03')
        
        # MODEL_INSTANCE = ResNet()
        # MODEL, cfg = utils.load_checkpoint(
        #     # Path(r'checkpoints\cifar10\resnet_default_randCrop_weakerAug\weakened_aug_train_2026-05-26_08-53-18'),
        #     Path(r'checkpoints\cifar10\resnet_default_randCrop_weakerAug\smallerLr_doubleDecay_train_2026-05-26_09-34-20'),
        #     MODEL_INSTANCE,
        # )
        # import datasets
        # wrapper.test_model(MODEL, datasets.cifar10_train, datasets.cifar10_test, cfg.train_val_split_seed, nn.CrossEntropyLoss(), show_confidence_dist=True)

    else: 
        # prepare args
        import datasets
        TRAIN_DATASET = datasets.cifar10_train
        TEST_DATASET = datasets.cifar10_test
        MODEL_INSTANCE = ResNet()
        CRITERION_CLASS = nn.CrossEntropyLoss
        DATASET_NAME = 'cifar10'
        MODEL_NAME = 'resnet_fixedValsetNormalization'
        CHECKPOINT_PREFIX = 'train' # 'weakened_aug_train'
        
        summary(MODEL_INSTANCE, input_size=(64, 3, 32, 32))
        if args.cont:
            checkpoint_path = Path(
                r'checkpoints\cifar10\resnet_fixedValsetNormalization\cont_from_highWeightDecay_2026-05-26_22-39-51'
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
                new_optim_configs=(tuple(), {"lr": 0.001, "momentum": 0.9, "weight_decay": 2e-4}),
                new_scheduler_class=optim.lr_scheduler.CosineAnnealingLR,
                new_scheduler_configs=(tuple(), {"T_max": 90, "eta_min": 0.0007}),
                validate=True,
                save=True,
                num_epoch_this_time=60,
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
        

