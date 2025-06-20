# src/models/custom_resnet_ats.py
import torch
import torch.nn as nn
from timm.models import create_model

from src.models.ats_module import AdaptiveTokenSuppression
#from src.utils import setup_logging

#logger = setup_logging("./logs/custom_resnet_ats.log")  # Adjust path as needed

class ResNetWithATS(nn.Module):
    def __init__(self, config, num_classes=14):
        super().__init__()
        self.config = config
        self.num_classes = num_classes

        model_name = config.get('name', 'resnet50')
        if not model_name or not isinstance(model_name, str):
            raise ValueError(f"Invalid model name: {model_name}")

        pretrained_timm = config.get('pretrained_timm', True)

        # Load ResNet backbone from timm
        self.backbone = create_model(
            model_name,
            pretrained=pretrained_timm,
            num_classes=0,  # Remove default head
            global_pool=''  # We'll handle pooling ourselves
        )

        ats_cfg = config.get('ats_module', {})
        self.target_layer_name = ats_cfg.get('target_layer_name', 'layer4') if ats_cfg else None

        self.ats_module = None
        self.hook_handle = None
        self.last_selected_tokens = None

        if ats_cfg:
            target_layer = None
            for name, module in self.backbone.named_modules():
                if name == self.target_layer_name:
                    target_layer = module
                    break

            if target_layer is None:
                raise ValueError(f"Target layer '{self.target_layer_name}' not found in backbone.")

            ats_dim = 2048  # For ResNet50 layer4 output channels
            suppression_ratio = ats_cfg.get('suppression_ratio', 0.5)

            self.ats_module = AdaptiveTokenSuppression(
                dim=ats_dim,
                suppression_ratio=suppression_ratio,
                use_sigmoid=True
            )

            self.hook_handle = target_layer.register_forward_hook(self._ats_forward_hook)

        self.feature_dim = self.backbone.num_features
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

    def _ats_forward_hook(self, module, input, output):
        B, C, H, W = output.shape
        tokens = output.view(B, C, -1).permute(0, 2, 1)  # (B, H*W, C)

        selected_tokens, _, _ = self.ats_module(tokens)  # (B, num_keep_tokens, C)
        self.last_selected_tokens = selected_tokens

        return output

    def forward(self, x):
        features_from_backbone_raw = self.backbone(x)

        if self.ats_module:
            if self.last_selected_tokens is None:
                logger.error("ATS module enabled but last_selected_tokens not set by hook.")
                features_for_pooling = features_from_backbone_raw.view(
                    features_from_backbone_raw.shape[0],
                    features_from_backbone_raw.shape[1],
                    -1
                ).permute(0, 2, 1)
                pooled_features = features_for_pooling.mean(dim=1)
            else:
                pooled_features = self.last_selected_tokens.mean(dim=1)
            self.last_selected_tokens = None
        else:
            if features_from_backbone_raw.dim() == 4:
                pooled_features = features_from_backbone_raw.mean(dim=(-1, -2))
            else:
                pooled_features = features_from_backbone_raw
                logger.warning("Backbone output not 4D, assuming it's already pooled.")

        logits = self.classifier(pooled_features)
        return logits
