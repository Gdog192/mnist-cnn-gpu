import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. Hyperparameters
BATCH_SIZE = 64
EPOCHS = 3
LR = 0.001

# 2. Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# 3. Transforms
transform = transforms.Compose([
    transforms.ToTensor(),                 # [0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # standard MNIST norm
])

# 4. Datasets & loaders
train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# 5. Model (CNN)
class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.relu  = nn.ReLU()
        self.fc1   = nn.Linear(64 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))   # [B,32,28,28]
        x = self.pool(x)               # [B,32,14,14]
        x = self.relu(self.conv2(x))   # [B,64,14,14]
        x = self.pool(x)               # [B,64,7,7]
        x = x.view(x.size(0), -1)      # flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)                # logits [B,10]
        return x

model = MNIST_CNN().to(device)

# 6. Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# 7. Training loop
train_losses = []

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

# 8. Evaluation
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_acc = correct / total
print(f"Test Accuracy: {test_acc:.4f}")
# 10. Save model
torch.save(model.state_dict(), "../mnist_cnn.pt")
print("Saved model to mnist_cnn.pt")


# 9. Plot training loss
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MNIST CNN Training Loss")
plt.grid(True)
plt.savefig("../plots/mnist_cnn_loss.png", dpi=150)
plt.show()
