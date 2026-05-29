import torch
import torch.nn as nn

class MultiClassCELoss(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.class_weights = class_weights
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)

    def forward(self, logits, target):
        return self.criterion(logits, target)