import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveTokenSuppression(nn.Module):
    def __init__(self, dim, suppression_ratio=0.5, use_sigmoid=True):
        super().__init__()
        self.dim = dim
        self.suppression_ratio = suppression_ratio # Target ratio of tokens to keep (1 - drop_ratio)
        self.use_sigmoid = use_sigmoid

        # Learnable projection to get importance scores per token
        self.importance_scorer = nn.Linear(dim, 1)
        # Or a more complex scorer:
        # self.importance_scorer = nn.Sequential(
        # nn.Linear(dim, dim // 2),
        # nn.ReLU(),
        # nn.Linear(dim // 2, 1)
        # )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tokens, shape (B, N, D) where N is num_tokens, D is dim.
        Returns:
            torch.Tensor: Selected tokens after suppression.
            torch.Tensor: Indices of selected tokens (optional, for visualization or other uses).
            torch.Tensor: Importance scores (optional, for visualization).
        """
        B, N, D = x.shape
        
        # Get importance scores
        scores = self.importance_scorer(x) # (B, N, 1)
        if self.use_sigmoid:
            scores = torch.sigmoid(scores) # Normalize scores to [0, 1]
        
        # Determine number of tokens to keep
        num_keep_tokens = int(N * self.suppression_ratio)
        if num_keep_tokens < 1: num_keep_tokens = 1 # Keep at least one token
        if num_keep_tokens > N: num_keep_tokens = N

        # Select top-k tokens based on scores
        # We want to keep the tokens with highest scores
        # For each item in batch, sort scores and get indices
        # This can be done efficiently with torch.topk
        
        # Squeeze scores for topk: (B, N)
        squeezed_scores = scores.squeeze(-1)
        
        # Get the indices of the top-k tokens
        _, keep_indices = torch.topk(squeezed_scores, k=num_keep_tokens, dim=1, sorted=False) # (B, num_keep_tokens)
        
        # Gather the selected tokens
        # We need to expand keep_indices to match the dimension of x for gather
        # keep_indices: (B, num_keep_tokens) -> (B, num_keep_tokens, D)
        keep_indices_expanded = keep_indices.unsqueeze(-1).expand(B, num_keep_tokens, D)
        
        # Use gather to select tokens. x is (B, N, D)
        selected_tokens = torch.gather(x, dim=1, index=keep_indices_expanded)

        # For visualization or debugging, you might also return the full scores
        # and the mask if you were to implement it via masking instead of gathering.
        return selected_tokens, keep_indices, scores.squeeze(-1)