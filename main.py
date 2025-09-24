import torch
from torch import nn
import torchvision
from torchvision.transforms import ToTensor
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image


MNIST_DATA_SET_PATH = "../MNISTDataset/"

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

learning_rate = 1e-3
batch_size = 64
epochs = 40

def train_loop(dataloader: DataLoader, model: NeuralNetwork, loss_fn: nn.CrossEntropyLoss, optimizer: torch.optim.SGD):
    size = len(dataloader.dataset)
    model.train()

    for batch, (img, label) in enumerate(dataloader):
        pred = model(img)
        loss = loss_fn(pred, label)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(img)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")


def train_model():
    mnist_train_ds = torchvision.datasets.MNIST(
        root=MNIST_DATA_SET_PATH,
        train=True,
        download=True,
        transform=ToTensor()
    )

    mnist_test_ds = torchvision.datasets.MNIST(
        root=MNIST_DATA_SET_PATH,
        train=False,
        download=True,
        transform=ToTensor()
    )

    train_data = DataLoader(mnist_train_ds, batch_size)
    test_data = DataLoader(mnist_test_ds, batch_size)
    
    print("Loaded training and test data")

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"Using device: {device}")

    model = NeuralNetwork().to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_data, model, loss_fn, optimizer)
        test_loop(test_data, model, loss_fn)

    torch.save(model.state_dict(), 'model_weights.pth')
    print("Done!")

def main():
    train_model()

if __name__ == "__main__": 
    main()