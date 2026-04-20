import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision
import numpy as np
import cv2
import matplotlib.pyplot as plt
from model_lab import ResNetLAB
from model_baseline import ResNetBaseline

# --- Grad-CAM Helper ---
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hook for gradients
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        # Forward pass
        output = self.model(x)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        # Zero grads
        self.model.zero_grad()
        
        # Backward pass for target class
        target = output[0, class_idx]
        target.backward()
        
        # Pool the gradients across the channels
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight the activations by the gradients
        # activations: (1, 512, 4, 4)
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average the channels of the activations to get the heatmap
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        
        # ReLU on top
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap = heatmap.cpu().detach().numpy()
        heatmap /= np.max(heatmap) + 1e-8
        
        return heatmap, class_idx

def overlay_heatmap(img_tensor, heatmap):
    # img_tensor: (3, 32, 32) normalized
    # Un-normalize for display
    inv_normalize = transforms.Normalize(
        mean=[-0.4914/0.2023, -0.4822/0.1994, -0.4465/0.2010],
        std=[1/0.2023, 1/0.1994, 1/0.2010]
    )
    img = inv_normalize(img_tensor).permute(1, 2, 0).cpu().numpy()
    img = np.clip(img, 0, 1)
    
    # Resize heatmap to image size
    heatmap = cv2.resize(heatmap, (32, 32))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    
    # Overlay
    superimposed = heatmap * 0.4 + img * 0.6
    superimposed = np.clip(superimposed, 0, 1)
    
    return img, superimposed

def run_visualization():
    print("Loading Models...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load Baseline
    base_net = ResNetBaseline().to(device)
    try:
        base_net.load_state_dict(torch.load('baseline.pth', map_location=device))
        print("Loaded baseline.pth")
    except FileNotFoundError:
        print("Error: baseline.pth not found. Run training first!")
        return

    # Load LAB
    lab_net = ResNetLAB().to(device)
    try:
        lab_net.load_state_dict(torch.load('lab.pth', map_location=device))
        print("Loaded lab.pth")
    except FileNotFoundError:
        print("Error: lab.pth not found. Run training first!")
        return
        
    base_net.eval()
    lab_net.eval()
    
    # Init Grad-CAM on the last layer (layer4)
    # Note: ResNet structure is layer1..4. We hook into layer4
    cam_base = GradCAM(base_net, base_net.layer4)
    cam_lab = GradCAM(lab_net, lab_net.layer4)
    
    # Get a test image
    print("Getting a test image...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    # Pick a few specific indices that might be interesting
    # Index 10 is usually a plane or car? Let's check a few.
    indices = [10, 15, 20] 
    
    plt.figure(figsize=(10, 10))
    
    for i, idx in enumerate(indices):
        img_tensor, label = testset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        # Generate Heatmaps
        hm_base, pred_base = cam_base(img_tensor)
        hm_lab, pred_lab = cam_lab(img_tensor)
        
        img_orig, over_base = overlay_heatmap(img_tensor.squeeze(), hm_base)
        _, over_lab = overlay_heatmap(img_tensor.squeeze(), hm_lab)
        
        # Plot
        # Row i: Original | Baseline | LAB
        plt.subplot(len(indices), 3, i*3 + 1)
        if i == 0: plt.title("Original")
        plt.imshow(img_orig)
        plt.axis('off')
        
        plt.subplot(len(indices), 3, i*3 + 2)
        if i == 0: plt.title(f"Baseline (Pred: {pred_base})")
        plt.imshow(over_base)
        plt.axis('off')
        
        plt.subplot(len(indices), 3, i*3 + 3)
        if i == 0: plt.title(f"Innovation (Pred: {pred_lab})")
        plt.imshow(over_lab)
        plt.axis('off')
        
    output_file = 'visualization_result.png'
    plt.savefig(output_file)
    print(f"Visualization saved to {output_file}")

if __name__ == "__main__":
    run_visualization()
