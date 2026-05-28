import torchvision

mnist_train = torchvision.datasets.MNIST(
    "./data",
    train=True,
    download=True,
)

mnist_test = torchvision.datasets.MNIST(
    "./data",
    train=False,
    download=True,
)

cifar10_train = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True
)

cifar10_test = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True
)