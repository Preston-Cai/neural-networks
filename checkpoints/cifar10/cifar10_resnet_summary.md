# Checkpoint Info for customized ResNet models on the CIFAR10 task

| Model | Best Train Acc | Best Train Loss | Best Validation Acc | Best Validation Loss | Test Acc | Test Loss | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resnet_default_randCrop_weakerAug-weakened_aug | 94.36% | 0.161 | 88.44% | 0.351 | 87.89% | 0.381 | This result is not entirely final. |
| resnet_default_randCrop_weakerAug-smallerLr_doubleDecay | 93.56% | 0.186 | 88.2% | 0.350 | 87.78% | 0.370 | 1. This result is not entirely final; 2. After I fixed the data initial normalization for the test dataset (originally used std and mean computed from the test dataset, now use train dataset std and mean), the test acc went up to 87.93%, loss is 0.381. | 
| resnet_fixedValsetNormalization | 98.88% | 0.038 | 89.84% | 0.389 | 88.74% | 0.469 | Best performance so far (close to 90%). I fixed the normalization for validation and test set (previously I used their own stats but now I use std and mean computed from train dataset for all tasks). |