import torch
import torch.nn as nn
import torch.nn.functional as F
from model_lab import LightweightAttention

# Standard ResNet Basic Block (for 224x224 models)
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, use_lab=False):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.use_lab = use_lab
        if self.use_lab:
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
        
        if self.use_lab:
            out = self.lab(out)
            
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet18_Tomato(nn.Module):
    """
    Standard ResNet-18 architecture for 224x224 images.
    Can be toggled to use LAB or not.
    """
    def __init__(self, num_classes=10, use_lab=False):
        super(ResNet18_Tomato, self).__init__()
        self.in_planes = 64
        
        # Initial layers for ImageNet-sized inputs (224x224)
        # 7x7 conv, stride 2, padding 3
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1, use_lab=use_lab)
        self.layer2 = self._make_layer(128, 2, stride=2, use_lab=use_lab)
        self.layer3 = self._make_layer(256, 2, stride=2, use_lab=use_lab)
        self.layer4 = self._make_layer(512, 2, stride=2, use_lab=use_lab)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride, use_lab):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride, use_lab))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
