import torch
import torchvision
from torchvision.transforms import ToTensor

MNIST_DATA_SET_PATH = "../MNISTDataset/"

mnist_train_ds = torchvision.datasets.MNIST(
    root=MNIST_DATA_SET_PATH,
    train=True,
    download=True,
    transform=ToTensor()
)