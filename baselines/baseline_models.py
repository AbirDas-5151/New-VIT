#baselines/baseline_models.py
import torch
import torch.nn as nn
import timm
from src.models.classification_heads import MultiLabelClassificationHead # Reusing head

class BaselineResNet(nn.Module):
    def __init__(self, model_name='resnet50', num_classes=14, pretrained=True):
        super().__init__()
        # num_classes=0 for feature extraction. global_pool='avg' ensures a (B, feature_dim) output
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')
        
        # CORRECTED: Use self.backbone.num_features to get the output feature dimension of the backbone
        feature_dim = self.backbone.num_features 
        
        self.head = MultiLabelClassificationHead(feature_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x) # (B, feature_dim) due to global_pool='avg'
        logits = self.head(features)
        return logits

class BaselineDenseNet(nn.Module):
    def __init__(self, model_name='densenet121', num_classes=14, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')
        
        # CORRECTED: Use self.backbone.num_features
        feature_dim = self.backbone.num_features
        
        self.head = MultiLabelClassificationHead(feature_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features)
        return logits

class BaselineViT(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224', num_classes=14, pretrained=True, global_pool='cls'):
        super().__init__()
        # For ViT, global_pool can be 'cls' or 'avg'. num_classes=0 gets features.
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool=global_pool) 
        
        # ViT models in timm use 'embed_dim' for the feature dimension, which you already had correct!
        feature_dim = self.backbone.embed_dim 
        
        self.head = MultiLabelClassificationHead(feature_dim, num_classes)
        self.global_pool = global_pool


    def forward(self, x):
        # timm's ViT with num_classes=0 and global_pool='cls' or 'avg' returns (B, embed_dim)
        features = self.backbone(x)
        logits = self.head(features)
        return logits

# Example usage (will now work as expected):
# resnet_baseline = BaselineResNet(num_classes=14)
# densenet_baseline = BaselineDenseNet(num_classes=14)
# vit_baseline = BaselineViT(num_classes=14)
# dummy_input = torch.randn(2, 3, 224, 224)
# print("ResNet out:", resnet_baseline(dummy_input).shape)
# print("DenseNet out:", densenet_baseline(dummy_input).shape)
# print("ViT out:", vit_baseline(dummy_input).shape)