import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets,transforms
from torch.utils.data import DataLoader 

device = "mps" if torch.backends.mps.is_available() else "cpu";
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])


train_dataset = datasets.ImageFolder(root="./data/train",transform=transform)
test_dataset = datasets.ImageFolder(root="./data/test",transform=transform)

train_Loader = DataLoader(train_dataset,batch_size=64,shuffle=True)
test_Loader = DataLoader(test_dataset,batch_size=64)


class CNN(nn.Module):
    def __init__(self):
        super().__init__() 
        self.conv1 = nn.Conv2d(3,32,kernel_size=3,stride=1,padding=0)
        self.conv2 = nn.Conv2d(32,64,kernel_size=3,stride=1,padding=0)
        self.conv3 = nn.Conv2d(64,128,kernel_size=3,stride=1,padding=0)
        self.pool = nn.MaxPool2d(2) 
        self.fc1 = nn.Linear(128*30*30,128)
        self.fc2 = nn.Linear(128,64)
        self.fc3 = nn.Linear(64,1)
    
    def forward(self,x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = torch.flatten(x,1); # input , start dim , end dim
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


model = CNN();
model.to(device=device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
print("Model training has started on "+device)
epochs = 10
for epoch in range(0,epochs):
    model.train()
    for img , label in train_Loader:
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
    for images, labels in test_Loader:
        images = images.to(device)
        labels = labels.to(device)
        labels = labels.float().unsqueeze(1)
        outputs = model(images)
        predicted = (torch.sigmoid(outputs) > 0.5).int()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("Accuracy:", 100 * correct / total)
torch.save(model.state_dict(), "cnn_model.pth")
print("Model saved successfully.")