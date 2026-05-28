# Checkpoint Info for CNN models on the CIFAR10 task

| Model | Best Train Acc | Best Train Loss | Best Validation Acc | Best Validation Loss | Test Acc | Test Loss | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_1-32-64_1024-128-10_SGD | 97.24% | 3.733e-05 | n/a | n/a | 71.0% | 2.741 | On the validation dataset, even separate from training set, it gives high acc. A likely explanation is I trained this model two stages, and the validation dataset is different, so validation dataset got leaked already to the model. I might want to restart the training and use the same seed throughout to avoid misleading validation results. |
| cnn_1-32-64_1024-128-10_no_validation_leak | n/a | n/a | 72.0% | 0.01 | 68.05% | 1.797 | After fixing the problem that the validation set was seen by the model, the data looks more understandable. | 
| cnn_1-32-64_1024-128-10_normalize | n/a | n/a | 75.52% | 2.50 | 74.87% | 2.50 | Normalize inputs with the computed dataset stat. DEBUG Note: I found out that I have been logging the train loss rather than the validation loss, so all the validation loss data before this run is invalid!! |
| cnn_1-32-64_1024-128-10_dataAug | 94.86% | 0.145 | 79.2% | 0.653 | 77.42% | 0.982 | Fixed data augmentation mistake (always rotate image 30-50 degrees in training but not in validation) and the original misleading inconsistency between validation acc and training acc is fixed; used weight decay 1e-4 | 
| cnn_1-32-64_1024-128-10_dataAug_batchNorm_weightDecay_dropout | 91.98% | 0.240 | 82.48% | 0.561 | 82.51% | 0.566 | better performance than the fixed data augmentation version. |
| cnn_3-32-32-64-64-128_128-10_continue_0.003_lr_cosAnenealLR | 88.25% | 0.342 | 87.64% | 0.385 | 86.46% | 0.408 | |