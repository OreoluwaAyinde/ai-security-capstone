import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor()
])

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1,16,3)
        self.conv2 = nn.Conv2d(16,32,3)
        self.fc1 = nn.Linear(32*24*24,128)
        self.fc2 = nn.Linear(128,10)

    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = CNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

def train():
    model.train()
    for epoch in range(2):
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            total += loss.item()

        print("Epoch", epoch+1, "Loss:", total)

def test():
    model.eval()
    correct=0
    total=0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            pred = output.argmax(dim=1)
            correct += (pred==labels).sum().item()
            total += labels.size(0)

    acc = correct/total
    print("Clean Accuracy:", acc*100)
    return acc

def fgsm_attack(image, epsilon, grad):
    adv = image + epsilon*grad.sign()
    adv = torch.clamp(adv,0,1)
    return adv

def attack():
    model.eval()
    correct=0
    total=0
    epsilon=0.25

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        images.requires_grad=True

        output = model(images)
        loss = criterion(output, labels)

        model.zero_grad()
        loss.backward()

        adv = fgsm_attack(images, epsilon, images.grad.data)
        output2 = model(adv)

        pred = output2.argmax(dim=1)
        correct += (pred==labels).sum().item()
        total += labels.size(0)

    acc = correct/total
    print("FGSM Accuracy:", acc*100)
    return acc

def defend():
    model.train()

    for epoch in range(1):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            images.requires_grad=True

            output = model(images)
            loss = criterion(output, labels)

            model.zero_grad()
            loss.backward()

            adv = fgsm_attack(images,0.25,images.grad.data)

            optimizer.zero_grad()
            output2 = model(adv.detach())
            loss2 = criterion(output2, labels)
            loss2.backward()
            optimizer.step()

def graph(clean, attacked, defended):
    names=["Clean","Attacked","Defended"]
    vals=[clean*100, attacked*100, defended*100]

    plt.bar(names, vals)
    plt.ylabel("Accuracy %")
    plt.title("AI Security Results")
    plt.savefig("results.png")
    plt.show()

train()
clean = test()
attacked = attack()
defend()
defended = attack()

graph(clean, attacked, defended)