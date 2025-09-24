import torch
import argparse
import sys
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

def load_and_preprocess_custom_digit(image_path, invert_colors=True):
    # Load and convert to grayscale
    image = Image.open(image_path).convert('L')
    
    # Invert colors if needed (MNIST has white digits on black background)
    if invert_colors:
        image = transforms.functional.invert(image)
    
    # Preprocessing pipeline
    preprocess = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    tensor = preprocess(image)
    return tensor, image

def predict_custom_digit(model, image_path, device='cpu', invert_colors=True):
    # Load and preprocess image
    img_tensor, original_img = load_and_preprocess_custom_digit(image_path, invert_colors)
    
    # Add batch dimension and move to device
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    # Set model to evaluation mode
    model.eval()
    
    with torch.no_grad():
        # Get prediction
        output = model(img_tensor)
        predicted_class = torch.argmax(output, dim=1).item()
        
        # Get confidence
        probabilities = torch.softmax(output, dim=1)
        confidence = torch.max(probabilities).item()
        
        # Get all class probabilities
        all_probs = probabilities.squeeze().cpu().numpy()
    
    return predicted_class, confidence, all_probs, img_tensor.squeeze().cpu()

def predict_one_image(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuralNetwork().to(device)  # Replace with your model
    model.load_state_dict(torch.load('model_weights.pth', weights_only=True, map_location=device))

    try:
        # Predict digit
        predicted_digit, confidence, all_probs, processed_img = predict_custom_digit(
            model, image_path, device, invert_colors=True
        )
        # Visualize results
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show processed image
        ax1.imshow(processed_img, cmap='gray')
        ax1.set_title(f'Processed Image\nPredicted: {predicted_digit}\nConfidence: {confidence:.2f}')
        ax1.axis('off')
        
        # Show probability distribution
        ax2.bar(range(10), all_probs)
        ax2.set_xlabel('Digit Class')
        ax2.set_ylabel('Probability')
        ax2.set_title('Prediction Probabilities')
        ax2.set_xticks(range(10))
        
        plt.tight_layout()
        plt.show()
        
        print(f"Predicted digit: {predicted_digit}")
        print(f"Confidence: {confidence:.4f}")
        print("All probabilities:")
        for i, prob in enumerate(all_probs):
            print(f"  Digit {i}: {prob:.4f}")
            
    except FileNotFoundError:
        print(f"Image file '{image_path}' not found!")
    except Exception as e:
        print(f"Error processing image: {e}")


def main():
    parser = argparse.ArgumentParser(description="Train model or predict an image.")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--predict", type=str, help="Path to an image to predict")

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()

    if args.train:
        train_model()

    if args.predict:
        predict_one_image(args.predict)

if __name__ == "__main__": 
    main()