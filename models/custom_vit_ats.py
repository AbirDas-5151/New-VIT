#custom_vit_ats.py

import torch
import torch.nn as nn
import timm # For ViT backbone

from .ats_module import AdaptiveTokenSuppression
from .classification_heads import MultiLabelClassificationHead

class SelfSupervisedViTWithATS(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224', num_classes=14, pretrained=True,
                 ats_suppression_ratio=0.5, ats_locations=None, global_pool='cls'):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.global_pool = global_pool # 'cls' or 'avg'

        # Load ViT backbone
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0) # num_classes=0 for feature extraction
        embed_dim = self.backbone.embed_dim

        # Initialize ATS modules
        self.ats_modules = nn.ModuleList()
        self.ats_locations = ats_locations if ats_locations else [] # e.g., [0, 3, 6, 9] for before these blocks

        if self.ats_locations:
            for _ in self.ats_locations:
                self.ats_modules.append(AdaptiveTokenSuppression(embed_dim, suppression_ratio=ats_suppression_ratio))
        
        # Classification head
        self.head = MultiLabelClassificationHead(embed_dim, num_classes)

        # For SSL, a projection head is often added. This can be part of CDSPModule or here.
        # self.projection_head = nn.Sequential(...) # For contrastive pretraining

    def forward_features(self, x):
        B = x.shape[0]
        x = self.backbone.patch_embed(x) # (B, N_patches, Embed_dim)
        
        # Add CLS token and pos_embed
        cls_token = self.backbone.cls_token.expand(B, -1, -1) # (B, 1, Embed_dim)
        x = torch.cat((cls_token, x), dim=1) # (B, N_patches+1, Embed_dim)
        x = x + self.backbone.pos_embed # (B, N_patches+1, Embed_dim)
        x = self.backbone.pos_drop(x)

        ats_idx = 0
        for i, blk in enumerate(self.backbone.blocks):
            if i in self.ats_locations and ats_idx < len(self.ats_modules):
                # Separate CLS token before ATS, apply ATS only to patch tokens
                cls_tokens_current = x[:, 0:1, :]    # (B, 1, D)
                patch_tokens_current = x[:, 1:, :] # (B, N_current, D)
                
                patch_tokens_current, _, _ = self.ats_modules[ats_idx](patch_tokens_current)
                ats_idx += 1
                
                x = torch.cat((cls_tokens_current, patch_tokens_current), dim=1)

            x = blk(x)
        
        x = self.backbone.norm(x) # LayerNorm after blocks
        return x

    def forward_head(self, x):
        if self.global_pool == 'avg':
            # Average pool patch tokens (excluding CLS token if it was kept separate)
            # If CLS token was processed with patch tokens by ATS, decide how to handle it
            # Simplest: average all tokens after final block
            pooled_output = x.mean(dim=1)
        elif self.global_pool == 'cls':
            pooled_output = x[:, 0] # Use CLS token
        else:
            raise ValueError(f"Unsupported global_pool type: {self.global_pool}")
            
        return self.head(pooled_output)

    def forward(self, x, return_features=False, return_projection=False):
        features = self.forward_features(x) # (B, N_final_tokens, D)
        
        if return_features: # For CDSP or other SSL methods
            # Decide what features to return for SSL.
            # Could be the CLS token, or global average of patch tokens from `features`
            if self.global_pool == 'cls':
                ssl_features = features[:, 0]
            else: # avg
                ssl_features = features[:, 1:].mean(dim=1) # Avg patch tokens
            
            if return_projection and hasattr(self, 'projection_head'):
                return self.projection_head(ssl_features)
            return ssl_features
            
        logits = self.forward_head(features)
        return logits

# Example Usage:
# model = SelfSupervisedViTWithATS(model_name='vit_base_patch16_224', num_classes=14, ats_locations=[2, 5, 8])
# dummy_input = torch.randn(2, 3, 224, 224)
# output_logits = model(dummy_input)
# print(output_logits.shape) # Should be (2, 14)
# features_for_ssl = model(dummy_input, return_features=True)
# print(features_for_ssl.shape) # Should be (2, embed_dim)