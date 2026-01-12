import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# 1. Same model definition as before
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
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 2. Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MNIST_CNN().to(device)
model.load_state_dict(torch.load("../mnist_cnn.pt", map_location=device))
model.eval()

# 3. Transform (same as training)
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

def predict_image(path):
    img = Image.open(path).convert("L")  # grayscale
    img_t = transform(img).unsqueeze(0).to(device)  # [1,1,28,28]

    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    digit = pred.item()
    confidence = conf.item()
    print(f"Predicted digit: {digit} (confidence: {confidence:.3f})")

if __name__ == "__main__":
    # Example: replace with your own image path
    predict_image("test_digit.png")
