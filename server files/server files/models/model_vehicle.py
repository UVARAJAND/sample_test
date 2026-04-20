import torch
import torch.nn as nn
import torch.nn.functional as F
from model_lab import LightweightAttention

class BottleneckLAB(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, use_lab=False):
        super(BottleneckLAB, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)
        
        self.use_lab = use_lab
        if self.use_lab:
            # Innovation: Attention on the output of the block
            self.lab = LightweightAttention(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        if self.use_lab:
            out = self.lab(out)

        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet50_Vehicle(nn.Module):
    def __init__(self, num_classes=196, use_lab=False):
        super(ResNet50_Vehicle, self).__init__()
        self.in_planes = 64

        # ResNet50 Start
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 3, stride=1, use_lab=use_lab)
        self.layer2 = self._make_layer(128, 4, stride=2, use_lab=use_lab)
        self.layer3 = self._make_layer(256, 6, stride=2, use_lab=use_lab)
        self.layer4 = self._make_layer(512, 3, stride=2, use_lab=use_lab)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BottleneckLAB.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride, use_lab):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(BottleneckLAB(self.in_planes, planes, stride, use_lab))
            self.in_planes = planes * BottleneckLAB.expansion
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
