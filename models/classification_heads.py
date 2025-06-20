# src/models/classification_heads.py
import torch
import torch.nn as nn

class MultiLabelClassificationHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        
        output = self.fc(x) # Logits, sigmoid will be applied in loss or evaluation
        # --- END TEMPORARY DEBUGGING LINES ---
        return output