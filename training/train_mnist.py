import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hw_aware_layer import MTJLinear

# 1. Define the MTJ-Aware Neural Network
class MTJ_Network(nn.Module):
    def __init__(self, num_states=4, noise_std=0.05):
        super(MTJ_Network, self).__init__()
        self.flatten = nn.Flatten()

        # We replace standard nn.Linear with out custom MTJLinear layer
        # 28x28 pixels = 784 input features
        self.layer1 = MTJLinear(784, 128, num_states=num_states, read_noise_std=noise_std)
        self.relu = nn.ReLU()
        self.layer2 = MTJLinear(128, 10, num_states=num_states, read_noise_std=noise_std)

    def forward(self, x):
        x = self.flatten(x)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

# 2. Training Setup
def train_model():
    # Hyperparameters
    epochs = 3
    learning_rate = 0.01
    batch_size = 64

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # load MNIST dataset
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root='../data', train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root='../data', train=False, transform=transform, download=True)


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # Initialize Model, loss function and optimizer
    # Simulate an MTJ with 4 conductance states and 5% read noise
    model = MTJ_Network(num_states=4, noise_std=0.05)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 3. Training Loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 200 == 0:
                print(f"Epoch: {epoch+1}/{epochs} | Batch: {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # 4. Evaluation Loop
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        accuracy = 100. * correct / len(test_loader.dataset)
        print(f" Epoch {epoch+1}, Test Accuracy: {accuracy: .2f}%\n")

if __name__ == "__main__":
    train_model()
