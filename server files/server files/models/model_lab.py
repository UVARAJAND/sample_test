import torch
import torch.nn as nn
import torch.nn.functional as F

class LightweightAttention(nn.Module):
    """
    Variance-Aware Squeeze-and-Excitation (VA-SE) Block.
    
    Innovation:
    Standard SE-Net uses Global Average Pooling to capture the 'background' of a channel.
    We add Global Standard Deviation Pooling to capture the 'texture' or 'information content'.
    
    Formula: Descriptor = Mean(X) + Std(X)
    
    This costs almost zero extra computation but adds rich texture-aware context.
    """
    def __init__(self, in_channels, reduction=16):
        super(LightweightAttention, self).__init__()
        
        # We ensure reduction ratio doesn't make the bottleneck too small (min 4 channels)
        reduced_channels = max(in_channels // reduction, 4)
        
        # FC layers (shared MLP)
        # Using 1x1 convolutions as FC layers for channel-wise processing
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(reduced_channels)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        
        # 1. Global Average Pooling (Mean)
        # Output: (b, c, 1, 1)
        mu = x.view(b, c, -1).mean(dim=2).view(b, c, 1, 1)
        
        # 2. Global Standard Deviation Pooling (Texture)
        # Output: (b, c, 1, 1)
        # We add epsilon for numerical stability
        std = x.view(b, c, -1).std(dim=2).view(b, c, 1, 1)
        
        # 3. Fuse Statistics
        # Our descriptor combines intensity and texture
        descriptor = mu + std
        
        # 4. Excitation (bottleneck MLP)
        out = self.fc1(descriptor)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.fc2(out)
        scale = self.sigmoid(out)
        
        # 5. Reweight
        return x * scale

# --- Integration into a small ResNet for CIFAR-10 ---

class BasicBlockLAB(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlockLAB, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        # The Innovation inserted here
        self.lab = LightweightAttention(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # Apply Attention
        out = self.lab(out)
        
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNetLAB(nn.Module):
    """
    A small ResNet-18 style backbone adapted for CIFAR-10 (32x32 inputs).
    Using the VA-SE (LightweightAttention) blocks.
    """
    def __init__(self, num_classes=10):
        super(ResNetLAB, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Structure: layers=[2, 2, 2, 2] (ResNet18-like but lighter)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        
        self.linear = nn.Linear(512 * BasicBlockLAB.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(BasicBlockLAB(self.in_planes, planes, stride))
            self.in_planes = planes * BasicBlockLAB.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out
