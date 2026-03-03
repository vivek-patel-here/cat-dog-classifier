import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets , transforms , models
from torchvision.models import EfficientNet_B0_Weights


device = "mps" if torch.backends.mps.is_available() else "cpu"
weights = EfficientNet_B0_Weights.IMAGENET1K_V1
transform=weights.transforms()

train_ds = datasets.ImageFolder(root="./data/train",transform=transform)
test_ds = datasets.ImageFolder(root="./data/test",transform=transform)

trainLoader = DataLoader(train_ds,batch_size=64,shuffle=True)
testLoader = DataLoader(test_ds,batch_size=64)

model = models.efficientnet_b0(weights=weights)
model.classifier[1] = nn.Linear( model.classifier[1].in_features, 1)

model.to(device=device)
criterion = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)
epochs =10

# freezing the layers 
for param in model.features.parameters():
    param.requires_grad = False

for epoch in range(0,epochs):
    model.train()
    for img , label in trainLoader:
        img = img.to(device)
        label = label.to(device)
        label = label.float().unsqueeze(1)
        optimizer.zero_grad()
        output=model(img) # forward propagation
        loss = criterion(output,label) # result and loss calculation
        loss.backward() # back propogation and update weights
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in testLoader:
        images = images.to(device)
        labels = labels.to(device)
        labels = labels.float().unsqueeze(1)
        outputs = model(images)
        predicted = (torch.sigmoid(outputs) > 0.5).int()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("Accuracy:", 100 * correct / total)
torch.save(model.state_dict(), "cnn_model_efficient_net_b0.pth")
print("Model saved successfully.")






