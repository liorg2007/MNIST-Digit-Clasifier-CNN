import torch
from torch import nn
import torch.nn.functional as F
import torchvision
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image


MNIST_DATA_SET_PATH = "../MNISTDataset/"

learning_rate = 1e-2
batch_size = 64
epochs = 10

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2,2)

        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(128*7*7, 512)
        self.dropout = nn.Dropout(0.5)
        self.linear2 = nn.Linear(512, 10)

    def forward(self, x):
        # Two convolution layers
        x = self.pool(F.relu(self.conv1(x)))
        x= self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))

        # Flatten the sample before passing to linear
        x = self.flatten(x)

        # The linear layers
        x = F.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)

        return x
    
def train_loop(dataloader: DataLoader, model: NeuralNetwork, loss_fn: nn.CrossEntropyLoss, optimizer: torch.optim.SGD, device):
    size = len(dataloader.dataset)
    model.train()

    for batch, (img, label) in enumerate(dataloader):
        img, label = img.to(device), label.to(device)
        pred = model(img)
        loss = loss_fn(pred, label)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(img)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test_loop(dataloader, model, loss_fn, device):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = NeuralNetwork()
    model.to(device)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_data, model, loss_fn, optimizer, device)
        test_loop(test_data, model, loss_fn, device)

    torch.save(model.state_dict(), 'model_weights.pth')
    print("Done!")

def main():
    train_model()

if __name__ == "__main__": 
    main()