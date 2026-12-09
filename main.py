import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32*7*7, 64), nn.ReLU(), nn.Linear(64, 10))
    def forward(self, x):
        return self.layers(x)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=3)
    args = p.parse_args()
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.ToTensor()
    train = DataLoader(datasets.MNIST('data', train=True, download=True, transform=transform), batch_size=128, shuffle=True)
    test = DataLoader(datasets.MNIST('data', train=False, download=True, transform=transform), batch_size=256)
    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        total = 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(y)
        print(f'Epoch {epoch+1}: loss={total/len(train.dataset):.4f}')
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item()
        x, y = next(iter(test))
        pred = model(x[:12].to(device)).argmax(1).cpu()
    accuracy = correct/len(test.dataset)
    print(f'Test accuracy: {accuracy:.2%}')
    with open('results.txt','w') as f:
        f.write(f'Epochs: {args.epochs}\nTest accuracy: {accuracy:.2%}\n')
    fig, axes = plt.subplots(3,4,figsize=(8,6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i,0], cmap='gray')
        ax.set_title(f'True: {y[i]} | Pred: {pred[i]}')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig('predictions.png')
    torch.save(model.state_dict(), 'model.pt')

if __name__ == '__main__':
    main()
