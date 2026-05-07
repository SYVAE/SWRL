'''Configuration settings'''
import numpy as np
import torch
import torch.nn as nn
# BatchNorm2d = nn.SyncBatchNorm
BatchNorm2d = nn.BatchNorm2d

class Dataprocess_cfg():
     imgSize = None
     channel = None

