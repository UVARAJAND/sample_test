import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import csv
import os
from model_lab import ResNetLAB
from model_baseline import ResNetBaseline

def get_dataloader(batch_size=128, fast_debug=False):
    print("Preparing Data...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    
    if fast_debug:
        print("!! FAST DEBUG MODE: Using small subset of data !!")
        train_indices = range(200)
        test_indices = range(100)
        trainset = torch.utils.data.Subset(trainset, train_indices)
        testset = torch.utils.data.Subset(testset, test_indices)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    return trainloader, testloader

def train_one_epoch(net, loader, criterion, optimizer, device):
    net.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
    if total == 0: return 0, 0
    
    acc = 100. * correct / total
    avg_loss = running_loss / (batch_idx + 1)
    
    return avg_loss, acc

def evaluate(net, loader, criterion, device):
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    if total == 0: return 0, 0

    acc = 100. * correct / total
    avg_loss = test_loss / (batch_idx + 1)
    return avg_loss, acc

def train_and_log(epochs=5, batch_size=128):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- Generating Training Metrics on {device.upper()} ---")
    
    trainloader, testloader = get_dataloader(batch_size, fast_debug=False)
    criterion = nn.CrossEntropyLoss()
    
    # Initialize models
    baseline = ResNetBaseline().to(device)
    lab = ResNetLAB().to(device)
    
    opt_base = optim.SGD(baseline.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    opt_lab = optim.SGD(lab.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    
    sched_base = optim.lr_scheduler.CosineAnnealingLR(opt_base, T_max=epochs)
    sched_lab = optim.lr_scheduler.CosineAnnealingLR(opt_lab, T_max=epochs)
    
    # LOGGING
    log_file = 'training_log.csv'
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'baseline_acc', 'baseline_loss', 'lab_acc', 'lab_loss'])
        
    print(f"Training for {epochs} epochs to generate curves...")
    
    for epoch in range(epochs):
        # Train
        b_loss, b_acc = train_one_epoch(baseline, trainloader, criterion, opt_base, device)
        l_loss, l_acc = train_one_epoch(lab, trainloader, criterion, opt_lab, device)
        
        # Evaluate
        b_val_loss, b_val_acc = evaluate(baseline, testloader, criterion, device)
        l_val_loss, l_val_acc = evaluate(lab, testloader, criterion, device)
        
        sched_base.step()
        sched_lab.step()
        
        print(f"Epoch {epoch+1}: Base Acc {b_val_acc:.2f}% | LAB Acc {l_val_acc:.2f}%")
        
        # Log to CSV
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, b_val_acc, b_val_loss, l_val_acc, l_val_loss])
            
    print(f"Metrics saved to {log_file}")
    print("Now run 'python plot_metrics.py' to generate the graphs!")

if __name__ == '__main__':
    train_and_log(epochs=5)
