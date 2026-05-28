# Checkpoint Info: fine tuning the pretrained resnet18 model

| Model | Best Train Acc | Best Train Loss | Best Validation Acc | Best Validation Loss | Test Acc | Test Loss | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained_resnet18_default - freeze all non-fc layers (after 7 epochs) | 80.32% | 0.579 | 80.5% | 0.573 | 78.06% | 0.680 | 1. In this experiement, only the last fc layer (which I modified to have outfeature == num_classes == 10, as opposed to original model 1000 classes on ImageNet dataset) is trainable. 2. This is the result after 7 epochs. Since the training is slow due to large compute, we stopped training as we see no stable increase in loss and acc. |
| pretrained_resnet18_default - unfreeze (all layers trainable) - after 2 epochs | 91.19% | 0.247 | 90.72% | 0.278 | 91.82% | 0.256 | Finally, I have a model acheiving over 90% on test dataset on CIFAR10. Each epoch takes around 1 hour. |
| pretrained_resnet18_default - unfreeze (all layers trainable) - after 11 epochs | 98.85% | 0.034 | 94.38% | 0.180 | 94.31% | 0.208 | Took around 9 hours to train 9 epochs. LR is still kept under just 0.01 even with the scheduler. |
| final_pretrained_resnet18_default - unfreeze (all layers trainable) - after 18 epochs | 99.91% | 0.0041 | 96.5% | 0.120 | 96.07% | 0.1366 | This is a remarkable result: over 96% test dataset acc on CIFAR10. |