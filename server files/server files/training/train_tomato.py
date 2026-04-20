import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import time
import os
from model_tomato import ResNet18_Tomato

def get_tomato_dataloaders(batch_size=64):
    print("Preparing Tomato Data...")
    
    # ImageNet standard normalization
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    data_dir = 'data/tomato'
    train_dir = os.path.join(data_dir, 'train')
    
    # Attempt to find validation/test dir
    val_dir = os.path.join(data_dir, 'validation') 
    if not os.path.exists(val_dir):
        if os.path.exists(os.path.join(data_dir, 'test')):
            val_dir = os.path.join(data_dir, 'test')
        elif os.path.exists(os.path.join(data_dir, 'val')):
            val_dir = os.path.join(data_dir, 'val')
        else:
            # Fallback: using train as val (not ideal but works for code check)
            print("Warning: No validation split found. using train for val.")
            val_dir = train_dir

    train_dataset = ImageFolder(train_dir, transform=train_transform)
    val_dataset = ImageFolder(val_dir, transform=val_transform)
    
    # Get number of classes automatically
    num_classes = len(train_dataset.classes)
    print(f"Detected {num_classes} classes: {train_dataset.classes}")

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, num_classes

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / len(loader), 100. * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return running_loss / len(loader), 100. * correct / total

def run_tomato_experiment():
    EPOCHS = 5
    BATCH_SIZE = 64
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running Tomato Experiment on {device}")
    
    train_loader, val_loader, num_classes = get_tomato_dataloaders(BATCH_SIZE)
    
    results = {}
    
    for model_name, use_lab in [("Baseline", False), ("Innovation (LAB)", True)]:
        print(f"\n--- Training {model_name} ---")
        
        model = ResNet18_Tomato(num_classes=num_classes, use_lab=use_lab).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
        
        start_time = time.time()
        
        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            
            print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
            
        total_time = time.time() - start_time
        results[model_name] = {'acc': val_acc, 'time': total_time}
        
        # Save
        torch.save(model.state_dict(), f"tomato_{model_name.lower().replace(' ', '_')}.pth")

    print("\n=== Final Results: Tomato Leaf Disease ===")
    print(f"{'Model':<20} | {'Val Acc':<10} | {'Time (s)':<10}")
    print("-" * 45)
    for name, res in results.items():
        print(f"{name:<20} | {res['acc']:<10.2f} | {res['time']:<10.2f}")

if __name__ == "__main__":
    run_tomato_experiment()
