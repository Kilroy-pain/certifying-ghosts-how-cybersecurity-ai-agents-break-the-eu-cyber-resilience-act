import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Dataset

# Define a simple neural network to simulate a Cybersecurity AI (CAI) agent
class SimpleCAIAgent(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleCAIAgent, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

# Simulate a dataset of vulnerabilities
class VulnerabilityDataset(Dataset):
    def __init__(self, num_samples, input_size):
        self.data = torch.rand((num_samples, input_size))
        self.labels = (torch.sum(self.data, dim=1) > input_size / 2).float().unsqueeze(1)  # Binary labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# Train the CAI agent
def train_cai_agent(model, dataloader, criterion, optimizer, epochs=10):
    for epoch in range(epochs):
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item()}")

# Test the CAI agent
def test_cai_agent(model, dataloader):
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

if __name__ == '__main__':
    # Hyperparameters
    input_size = 10
    hidden_size = 20
    output_size = 1
    num_samples = 1000
    batch_size = 32
    learning_rate = 0.01
    epochs = 10

    # Create dataset and dataloaders
    train_dataset = VulnerabilityDataset(num_samples, input_size)
    test_dataset = VulnerabilityDataset(num_samples // 2, input_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize the CAI agent model, loss function, and optimizer
    model = SimpleCAIAgent(input_size, hidden_size, output_size)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Train and test the model
    train_cai_agent(model, train_loader, criterion, optimizer, epochs)
    test_cai_agent(model, test_loader)