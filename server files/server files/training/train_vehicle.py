import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import time
import os
import copy
from model_vehicle import ResNet50_Vehicle

def get_dataloaders(batch_size=32):
    print("Preparing Vehicle Data...")
    
    # Standard normalization
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    # 1. Train Transform (Standard Augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    
    # 2. Test In-Domain (Clean)
    test_clean_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    # 3. Test Domain-Shift (Simulating "In-the-Wild" / CompCars conditions)
    # Adding Noise, Blur, Color Jitter to mimic poor quality surveillance/web images
    test_shift_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5), # Bad lighting
        transforms.GaussianBlur(kernel_size=3), # Blur
        transforms.ToTensor(),
        transforms.RandomErasing(p=1.0, scale=(0.02, 0.1)), # Occlusion/Erasure
        normalize,
    ])

    # Validated path based on user 'ls' output
    data_dir = 'data/stanford/car_data/car_data'
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    print(f"Loading Train from: {train_dir}")
    train_ds = ImageFolder(train_dir, transform=train_transform)
    
    print(f"Loading Test form: {test_dir}")
    test_clean_ds = ImageFolder(test_dir, transform=test_clean_transform)
    test_shift_ds = ImageFolder(test_dir, transform=test_shift_transform)
    
    num_classes = len(train_ds.classes)
    print(f"Detected {num_classes} classes.")
    
    loaders = {
        'train': DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4),
        'test_clean': DataLoader(test_clean_ds, batch_size=batch_size, shuffle=False, num_workers=4),
        'test_shift': DataLoader(test_shift_ds, batch_size=batch_size, shuffle=False, num_workers=4),
    }
    
    return loaders, num_classes

def evaluate(model, loader, device):
    model.eval()
    correct_1 = 0
    correct_5 = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            # Top-1
            _, pred_1 = outputs.max(1)
            correct_1 += pred_1.eq(labels).sum().item()
            
            # Top-5
            _, pred_5 = outputs.topk(5, 1, largest=True, sorted=True)
            correct_5 += pred_5.eq(labels.view(-1, 1).expand_as(pred_5)).sum().item()
            
            total += labels.size(0)
            
            all_preds.extend(pred_1.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    acc_1 = 100. * correct_1 / total
    acc_5 = 100. * correct_5 / total
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return acc_1, acc_5, f1

def train_vehicle_experiment():
    EPOCHS = 10 # ResNet50 needs a bit more time, but we keep it short for demo
    BATCH_SIZE = 32
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- Running Vehicle Experiment on {device} ---")
    
    loaders, num_classes = get_dataloaders(BATCH_SIZE)
    
    # We will just train LAB model for now to prove the concept, 
    # OR compare both if time permits. Let's compare both.
    
    results = {}
    
    for model_name, use_lab in [("Baseline (ResNet50)", False), ("Innovation (LAB ResNet50)", True)]:
        print(f"\n>> Training {model_name}...")
        model = ResNet50_Vehicle(num_classes=num_classes, use_lab=use_lab).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4) # Scratch training needs careful LR
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
        
        start_time = time.time()
        
        for epoch in range(EPOCHS):
            model.train()
            running_loss = 0.0
            
            for inputs, labels in loaders['train']:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            
            scheduler.step()
            
            # Quick eval on clean
            acc_1, _, _ = evaluate(model, loaders['test_clean'], device)
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(loaders['train']):.4f} | Val Acc: {acc_1:.2f}%")
            
        total_time = time.time() - start_time
        
        print(">> Evaluating final performance...")
        # Full Evaluation
        c_acc1, c_acc5, c_f1 = evaluate(model, loaders['test_clean'], device)
        s_acc1, s_acc5, s_f1 = evaluate(model, loaders['test_shift'], device)
        
        
        # Save Model Weights for Visualization
        save_name = "vehicle_baseline.pth" if "Baseline" in model_name else "vehicle_lab.pth"
        torch.save(model.state_dict(), save_name)
        print(f"Model weights saved to {save_name}")
        
    print("\n=================================================================================")
    print(f"{'Model':<25} | {'Test Set':<10} | {'Top-1':<8} | {'Top-5':<8} | {'F1-Macro':<8}")
    print("---------------------------------------------------------------------------------")
    for name, metrics in results.items():
        c = metrics['clean']
        s = metrics['shift']
        print(f"{name:<25} | {'Clean':<10} | {c[0]:<8.2f} | {c[1]:<8.2f} | {c[2]:<8.2f}")
        print(f"{name:<25} | {'Shift':<10} | {s[0]:<8.2f} | {s[1]:<8.2f} | {s[2]:<8.2f}")
        print("-" * 80)
        
    print(f"\nObservation: Check if Shift performance drops LESS for LAB than for Baseline.")

if __name__ == "__main__":
    train_vehicle_experiment()
