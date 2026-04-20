import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import cv2

# --- Import model architectures ---
from model_vehicle import ResNet50_Vehicle
from model_tomato import ResNet18_Tomato

# --- Constants ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Preprocessing pipeline (same for both tasks)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD)
])

# ----------------------------------------------------------------------
# Grad-CAM implementation
# ----------------------------------------------------------------------
class GradCAM:
    """Generate Grad-CAM heatmaps for a given model and target layer."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        self.hook_handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()

    def generate(self, input_tensor, class_idx=None):
        """
        input_tensor: batch of one image (1, C, H, W) on correct device.
        class_idx: target class (if None, uses top‑1 predicted class).
        Returns: (cam, class_idx) where cam is a 2D numpy array (H, W) in [0,1].
        """
        # Forward pass
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for the selected class
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        # Get gradients and activations
        gradients = self.gradients.cpu().numpy()[0]          # (C, H, W)
        activations = self.activations.cpu().numpy()[0]      # (C, H, W)

        # Global average pool gradients to obtain weights
        weights = np.mean(gradients, axis=(1, 2))            # (C,)

        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # Apply ReLU and normalize
        cam = np.maximum(cam, 0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Resize to input spatial dimensions
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        return cam, class_idx

def overlay_heatmap(image_pil, cam_np, alpha=0.5):
    """
    image_pil: original PIL image (RGB)
    cam_np: 2D numpy array (H, W) in [0,1] (same size as image_pil)
    Returns: PIL image with heatmap overlay.
    """
    # Resize cam to match image size (if needed)
    if cam_np.shape[:2] != (image_pil.height, image_pil.width):
        cam_np = cv2.resize(cam_np, (image_pil.width, image_pil.height))

    # Apply colormap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    blended = cv2.addWeighted(np.array(image_pil), 1 - alpha, heatmap, alpha, 0)
    return Image.fromarray(blended)

# ----------------------------------------------------------------------
# Model loading helpers (unchanged except for paths)
# ----------------------------------------------------------------------
def load_model_with_checkpoint(model_class, checkpoint_path, use_lab, device):
    if not os.path.exists(checkpoint_path):
        st.error(f"Checkpoint not found: {checkpoint_path}")
        return None

    state = torch.load(checkpoint_path, map_location='cpu')
    num_classes = state['fc.weight'].shape[0]
    model = model_class(num_classes=num_classes, use_lab=use_lab)
    model.load_state_dict(state)
    model.to(device).eval()
    return model

@st.cache_resource
def load_vehicle_models():
    baseline_path = "vehicle_baseline.pth"
    lab_path = "vehicle_lab.pth"
    baseline = load_model_with_checkpoint(ResNet50_Vehicle, baseline_path, use_lab=False, device=DEVICE)
    lab = load_model_with_checkpoint(ResNet50_Vehicle, lab_path, use_lab=True, device=DEVICE)
    return baseline, lab

@st.cache_resource
def load_tomato_models():
    baseline_path = "tomato_baseline.pth"
    lab_path = "tomato_innovation_(lab).pth"
    baseline = load_model_with_checkpoint(ResNet18_Tomato, baseline_path, use_lab=False, device=DEVICE)
    lab = load_model_with_checkpoint(ResNet18_Tomato, lab_path, use_lab=True, device=DEVICE)
    return baseline, lab

def predict(image, model, top_k=5):
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()
    top_probs, top_indices = torch.topk(probs, top_k)
    return top_probs.numpy(), top_indices.numpy()

# ----------------------------------------------------------------------
# Display function with Grad-CAM
# ----------------------------------------------------------------------
def display_comparison(image, baseline_model, lab_model, task_name, class_names=None):
    """
    Show side-by-side: input image, predictions, and Grad-CAM overlay for both models.
    """
    # Preprocess image once for Grad-CAM
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    col1, col2 = st.columns(2)

    # --- Baseline Column ---
    with col1:
        st.subheader("Baseline Model")
        # st.image(image, caption="Input Image", width=300)

        # Predictions
        probs, indices = predict(image, baseline_model)
        for i, (prob, idx) in enumerate(zip(probs, indices)):
            label = class_names[idx] if class_names and idx < len(class_names) else f"Class {idx}"
            st.write(f"{i+1}. **{label}**: {prob:.2%}")
            st.progress(float(prob))

        # Grad-CAM for top‑1 prediction
        target_layer = baseline_model.layer4   # last convolutional block
        gradcam = GradCAM(baseline_model, target_layer)
        with torch.set_grad_enabled(True):
            cam, pred_class = gradcam.generate(input_tensor, class_idx=None)
        gradcam.remove_hooks()
        overlay = overlay_heatmap(image, cam)
        label = class_names[pred_class] if class_names and pred_class < len(class_names) else f"Class {pred_class}"
        st.image(overlay, caption=f"Grad-CAM (top-1: {label})", width=300)

    # --- Lab Column ---
    with col2:
        st.subheader("Lab Model")
        # st.image(image, caption="Input Image", width=300)

        probs, indices = predict(image, lab_model)
        for i, (prob, idx) in enumerate(zip(probs, indices)):
            label = class_names[idx] if class_names and idx < len(class_names) else f"Class {idx}"
            st.write(f"{i+1}. **{label}**: {prob:.2%}")
            st.progress(float(prob))

        target_layer = lab_model.layer4
        gradcam = GradCAM(lab_model, target_layer)
        with torch.set_grad_enabled(True):
            cam, pred_class = gradcam.generate(input_tensor, class_idx=None)
        gradcam.remove_hooks()
        overlay = overlay_heatmap(image, cam)
        label = class_names[pred_class] if class_names and pred_class < len(class_names) else f"Class {pred_class}"
        st.image(overlay, caption=f"Grad-CAM (top-1: {label})", width=300)

# ----------------------------------------------------------------------
# Streamlit UI (unchanged)
# ----------------------------------------------------------------------
st.set_page_config(page_title="Model Comparison: Baseline vs Lab", layout="wide")
st.title("🔬 Model Comparison: Baseline vs Our Lab ")
st.markdown("""
This app compares our **Variance-Aware Lightweight Module** attention mechanism against a standard baseline.
Upload an image for either task and see the top‑5 predictions and Grad‑CAM heatmaps.
""")

tab1, tab2 = st.tabs(["🚗 Vehicle Classification (196 classes)", "🍅 Tomato Disease Classification (10 classes)"])

# ----- Vehicle Tab -----
with tab1:
    st.header("Vehicle Classification")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="vehicle")
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width=300)

        with st.spinner("Loading vehicle models..."):
            baseline_model, lab_model = load_vehicle_models()

        if baseline_model and lab_model:
            display_comparison(image, baseline_model, lab_model, "Vehicle")
        else:
            st.error("Could not load vehicle models. Check file paths.")

# ----- Tomato Tab -----
with tab2:
    st.header("Tomato Disease Classification")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="tomato")
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width=300)

        with st.spinner("Loading tomato models..."):
            baseline_model, lab_model = load_tomato_models()

        if baseline_model and lab_model:
            display_comparison(image, baseline_model, lab_model, "Tomato")
        else:
            st.error("Could not load tomato models. Check file paths.")

st.sidebar.markdown("""
### About the Innovation
**LAB** enhances standard SE blocks by adding **global standard deviation pooling** to capture texture information.  
Descriptor = Mean(X) + Std(X)  
This provides richer context with negligible extra computation.

### Grad‑CAM
The heatmaps highlight the image regions that most influence the model’s top‑1 prediction.
""")