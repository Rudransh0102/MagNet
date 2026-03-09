import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Import the network from your training script
# Use absolute pathing to prevent import errors
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from training.train_mnist import MTJ_Network

def calculate_hardware_metrics(num_states, total_parameters):
    """Estimates the energy and latency based on industry-relevant MTJ metrics."""
    write_energy_per_device = 100 + (num_states * 10) # in femtojoules (fJ)
    read_energy_per_device = 15 # in fJ
    read_latency_ns = 2.0 # nanoseconds
    
    total_read_energy_fj = total_parameters * read_energy_per_device
    total_read_energy_nj = total_read_energy_fj / 1e6 # Convert to nanojoules
    
    return total_read_energy_nj, read_latency_ns

def evaluate_config(noise_level, epochs=1):
    """Runs a fast training loop for a specific noise level to get accuracy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    
    # Absolute paths for the data folder
    data_dir = os.path.join(project_root, 'data')
    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    model = MTJ_Network(num_states=4, noise_std=noise_level).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Quick Training
    model.train()
    for epoch in range(epochs):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    # Evaluation
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            
    accuracy = 100. * correct / len(test_loader.dataset)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    energy_nj, latency_ns = calculate_hardware_metrics(num_states=4, total_parameters=total_params)
    
    return accuracy, energy_nj

def run_benchmarks():
    print("Starting MTJ Benchmarks...")
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    accuracies = []
    
    for noise in noise_levels:
        print(f"Testing Hardware Configuration -> Noise Std: {noise}")
        # Increased to 2 epochs so the model has a bit more time to learn the noise profile
        acc, energy = evaluate_config(noise_level=noise, epochs=2) 
        accuracies.append(acc)
        print(f"Result: Accuracy = {acc:.2f}% | Inference Energy = {energy:.2f} nJ\n")
        
    # --- PLOTTING THE RESULTS ---
    plt.figure(figsize=(8, 5))
    plt.plot(noise_levels, accuracies, marker='o', linestyle='-', color='b', linewidth=2)
    plt.title('Edge AI Performance: Accuracy vs. MTJ Read Noise', fontsize=14)
    plt.xlabel('MTJ Read Noise (Standard Deviation)', fontsize=12)
    plt.ylabel('Neural Network Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # FIX: Robust absolute pathing for saving the image
    results_dir = os.path.join(project_root, 'results')
    os.makedirs(results_dir, exist_ok=True) # Creates the folder if it's missing
    save_path = os.path.join(results_dir, 'accuracy_vs_noise.png')
    
    plt.savefig(save_path)
    print(f"Benchmark complete! Graph saved to: {save_path}")
    
    # Close the plot in the background to free memory
    plt.close()

if __name__ == "__main__":
    run_benchmarks()