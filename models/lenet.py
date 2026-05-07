import sys
import torch
import numpy as np
import torch.nn as nn
from torch.nn import functional as F

class LeNet(nn.Module):
    def __init__(self, out_dim=10, in_channel=1, img_sz=32):
        super(LeNet, self).__init__()


        self.kernel_size = []

        self.conv1 = nn.Conv2d(in_channel, 20, 5, bias=False, padding=2)
        self.bn1 = nn.BatchNorm2d(20, momentum=0.1)

        s = self.compute_conv_output_size(img_sz, 5, 1, 2)
        s = self.compute_conv_output_size(s, 3, 2, 1)

        self.conv2 = nn.Conv2d(20, 50, 5, bias=False, padding=2)
        self.bn2 = nn.BatchNorm2d(50, momentum=0.1)
        s = self.compute_conv_output_size(s, 5, 1, 2)
        s = self.compute_conv_output_size(s, 3, 2, 1)

        self.maxpool = torch.nn.MaxPool2d(3, 2, padding=1)
        self.relu = torch.nn.ReLU()

        self.drop1 = torch.nn.Dropout(0)
        self.drop2 = torch.nn.Dropout(0)

        self.fc1 = nn.Linear(50 * s * s, 800, bias=False)
        self.fc2 = nn.Linear(800, 500, bias=False)

        self.last = torch.nn.Linear(500,out_dim, bias=False)
        # self.last.in_features

    def compute_conv_output_size(self, size, kernel_size, stride=1, padding=0, dilation=1):
        return int(np.floor((size + 2 * padding - dilation * (kernel_size - 1) - 1) / float(stride) + 1))

    def features(self, x):
        h = self.maxpool(self.drop1(self.relu(self.bn1(self.conv1(x)))))
        h = self.maxpool(self.drop1(self.relu(self.bn2(self.conv2(h)))))

        h = h.reshape(x.size(0), -1)

        h = self.drop2(self.relu(self.fc1(h)))
        h = self.drop2(self.relu(self.fc2(h)))
        return h

    def logits(self, x):
        x = self.last(x)
        return x

    def forward(self, x):
        x = self.features(x)
        x = self.logits(x)
        return x

    def features_last(self,x):
        h = self.maxpool(self.drop1(self.relu(self.bn1(self.conv1(x)))))
        h = self.maxpool(self.drop1(self.relu(self.bn2(self.conv2(h)))))

        h = h.reshape(x.size(0), -1)

        h = self.drop2(self.relu(self.fc1(h)))
        h = self.drop2(self.relu(self.fc2(h)))
        return h

def LeNetC(out_dim=10):  # LeNet with color input
    return LeNet(out_dim=out_dim, in_channel=3, img_sz=32)