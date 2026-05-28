# Model export info
| Model name | train dataset stats (mean and std) | performance on their test dataset | input size | transforms required |
| --- | --- | --- | --- | --- |
| cifar10_resnet | std=[0.4912, 0.4821, 0.4465], mean=[0.2468, 0.2433, 0.2614] | 88.74% | (batch_size, 3, 32, 32) | convert to RGB, resize, ToTensor, and normalize with the given stats | 
| cifar10_pretrained_resnet18 | std=[0.4915, 0.4824, 0.4469], mean=[0.2472, 0.2436, 0.2618] | 96.07% | (batch_size, 3, 32, 32) | convert to RGB, resize, ToTensor, and normalize with the given stats | 
| mnist_cnn | N/A (no initial normalization) | 98.81% | (batch_size, 1, 28, 28) | convert to gray scale, resize, ToTensor
| mnist_mlp | N/A (no initial normalization) | 98.3% | (batch_size, 784) | convert to gray scale, resize, ToTensor, and flatten tensor starting from dim=1 |