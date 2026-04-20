import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, ImageFolder
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from PIL import Image

# Import Models
from model_baseline import ResNetBaseline
from model_lab import ResNetLAB
from model_tomato import ResNet18_Tomato
from model_vehicle import ResNet50_Vehicle

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Running Visualization on {device}")

# Grad-CAM Helper
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        self.model.eval()
        output = self.model(x)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        print(f"  Pred Class: {class_idx}")
        
        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        
        # Robust Normalization
        min_val, max_val = np.min(cam), np.max(cam)
        if max_val - min_val > 1e-5:
            cam = (cam - min_val) / (max_val - min_val)
        else:
            cam = np.zeros_like(cam) # or ones? zero safely
            
        return cam

def visualize_sample(dataset_name, model_base, model_lab, img_pil, save_name, mean, std, size=(224,224)):
    print(f"--> Visualizing {dataset_name} ({save_name})")
    
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    input_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # Layer Selection
    if dataset_name == 'CIFAR':
        target_base = model_base.layer4[-1]
        target_lab = model_lab.layer4[-1]
    elif dataset_name == 'Tomato':
        target_base = model_base.layer4[-1]
        target_lab = model_lab.layer4[-1]
    elif dataset_name == 'Vehicle':
        target_base = model_base.layer4[-1]
        target_lab = model_lab.layer4[-1]

    cam_base = GradCAM(model_base, target_base)
    cam_lab = GradCAM(model_lab, target_lab)
    
    mask_base = cam_base(input_tensor)
    mask_lab = cam_lab(input_tensor)
    
    img_orig = np.array(img_pil.resize(size)) / 255.0
    
    heatmap_base = cv2.applyColorMap(np.uint8(255 * mask_base), cv2.COLORMAP_JET)
    heatmap_base = np.float32(heatmap_base) / 255
    cam_img_base = heatmap_base + np.float32(img_orig)
    cam_img_base = cam_img_base / np.max(cam_img_base)

    heatmap_lab = cv2.applyColorMap(np.uint8(255 * mask_lab), cv2.COLORMAP_JET)
    heatmap_lab = np.float32(heatmap_lab) / 255
    cam_img_lab = heatmap_lab + np.float32(img_orig)
    cam_img_lab = cam_img_lab / np.max(cam_img_lab)
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.imshow(img_orig); plt.title("Original"); plt.axis('off')
    plt.subplot(1, 3, 2); plt.imshow(cam_img_base); plt.title(f"Baseline"); plt.axis('off')
    plt.subplot(1, 3, 3); plt.imshow(cam_img_lab); plt.title(f"Innovation (LAB)"); plt.axis('off')
    
    plt.savefig(save_name)
    plt.close()
    print(f"SUCCESS: Saved {save_name}")

def run_multi_vis():
    
    # --- 1. CIFAR-10 ---
    if os.path.exists("baseline.pth") and os.path.exists("lab.pth"):
        print("\n=== Generating 5 CIFAR-10 Examples ===")
        b = ResNetBaseline().to(device)
        l = ResNetLAB().to(device)
        b.load_state_dict(torch.load("baseline.pth", map_location=device))
        l.load_state_dict(torch.load("lab.pth", map_location=device))
        
        # Load dataset
        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True)
        # Random 5 indices
        indices = random.sample(range(len(testset)), 5)
        
        for i, idx in enumerate(indices):
            img_pil, _ = testset[idx]
            visualize_sample("CIFAR", b, l, img_pil, f"vis_cifar_{i+1}.png", 
                             mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010), size=(32,32))
    else:
        print("Skipping CIFAR (weights not found)")

    # --- 2. TOMATO ---
    if os.path.exists("tomato_baseline.pth"):
        print("\n=== Generating 5 Tomato Examples ===")
        b = ResNet18_Tomato(num_classes=9, use_lab=False).to(device)
        l = ResNet18_Tomato(num_classes=9, use_lab=True).to(device)
        b.load_state_dict(torch.load("tomato_baseline.pth", map_location=device))
        l.load_state_dict(torch.load("tomato_innovation_(lab).pth", map_location=device))
        
        # Collect all images
        all_images = []
        search_path = "data/tomato/validation"
        if not os.path.exists(search_path): search_path = "data/tomato/train"
        
        for root, _, files in os.walk(search_path):
            for f in files:
                if f.endswith(".jpg"): all_images.append(os.path.join(root, f))
        
        if len(all_images) >= 5:
            samples = random.sample(all_images, 5)
            for i, img_path in enumerate(samples):
                try:
                    img_pil = Image.open(img_path).convert("RGB")
                    visualize_sample("Tomato", b, l, img_pil, f"vis_tomato_{i+1}.png", 
                                     mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                except: pass
        else:
            print("Not enough Tomato images found.")

    # --- 3. VEHICLE ---
    if os.path.exists("vehicle_baseline.pth"):
        print("\n=== Generating 5 Vehicle Examples ===")
        b = ResNet50_Vehicle(use_lab=False).to(device)
        l = ResNet50_Vehicle(use_lab=True).to(device)
        b.load_state_dict(torch.load("vehicle_baseline.pth", map_location=device))
        l.load_state_dict(torch.load("vehicle_lab.pth", map_location=device))
        
        all_images = []
        search_path = "data/stanford/car_data/car_data/test"
        for root, _, files in os.walk(search_path):
             for f in files:
                if f.endswith(".jpg"): all_images.append(os.path.join(root, f))
                
        if len(all_images) >= 5:
            samples = random.sample(all_images, 5)
            for i, img_path in enumerate(samples):
                try:
                    img_pil = Image.open(img_path).convert("RGB")
                    visualize_sample("Vehicle", b, l, img_pil, f"vis_vehicle_{i+1}.png", 
                                     mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                except: pass
        else:
             print("Not enough Vehicle images found.")

if __name__ == "__main__":
    run_multi_vis()
