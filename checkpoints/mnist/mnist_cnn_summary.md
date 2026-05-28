# Checkpoint Info for CNN models on the MNIST task

| Model | Best Train Acc | Best Train Loss | Test Acc | Test Loss | Notes |
| --- | --- | --- | --- | --- | --- |
| cnn_1-16-32_1568-128-10_Adam | 97.42% | 0.0002 | 97.28% | 0.105 | very slow training (possibly due to first time training a CNN) |
| cnn_1-16-32_1568-128-10_SGD | 98.85% | 2.42e-05 | 98.81% | 0.039 | much faster training somehow than the first run with CNN
| cnn_1-32-64-128-256_256-72-10_SGD | 98.75% | 0.00045 | 98.81% | 0.00045 | |