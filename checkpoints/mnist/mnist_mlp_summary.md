# Checkpoint Info for MLP models on the MNIST task

| Model | Stage | Best Train Acc | Best Train Loss | Test Acc | Test Loss | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Linear_784-100-10 with SGD optimizer | best performance | 98.617% | 0.009 | 97.6% | 0.082 |  |
| Linear_784-100-10 with Adam optimizer | best performance | 98.05% | 3.03e-05 | 97.66% | 0.132 | This is faster training compared to SGD. It takes under 2 min to reach 95% acc, and around 5 min to reach 98%. Whereas SGD takes more than 40 minutes to reach 98%. At 2 min, it was under 90% acc (however it could also be due to first time training an MLP on this computer). |
| linear_784-300-10_hybrid_optim | First 30 epochs wih Adam optim | 98.38% | 8.19563723553074e-08 | 98.19% | 0.119 |  |
| linear_784-300-10_hybrid_optim | Switched to SGD and continue for 30 epochs | 99.883% | 2.235e-08 | 98.3% | 0.10 |  |
| linear_784-300-100-10_hybrid_optim (four layers) | First 30 epochs wih Adam optim | 98.08% | 7.450580152834618e-09 | 97.98% | 0.145 |  |
| linear_784-300-100-10_hybrid_optim (four layers) | Switched to SGD and continue for 30 epochs | 99.867% | 0.0 (so low that it was rounded to 0) | 98.24% | 0.098 |  |
| Linear_784-5-10 with Adam optimizer | best performance | 90.7% | 0.06 | 90.03% | 0.35 |  |
| Linear_784-100-10_SGD without activation function | best performance | 92.67% | 0.025 | 92.45% | 0.268 |  |
| Linear_784-100-10_one_hot_MSE_Adam | best performance | 97.78% | 6.656e-09 | 97.53% | 0.127 | MSE loss criterion works surprisingly well for this classificaiton problem |
