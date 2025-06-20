import torch
import torch.nn.functional as F

def nt_xent_loss(z_i, z_j, temperature=0.5):
    """
    NT-Xent loss for contrastive learning.
    Args:
        z_i (torch.Tensor): Embeddings of the first set of augmented views (B, D).
        z_j (torch.Tensor): Embeddings of the second set of augmented views (B, D).
        temperature (float): Temperature scaling factor.
    Returns:
        torch.Tensor: Computed NT-Xent loss.
    """
    B, D = z_i.size()
    
    # Normalize the representations
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    
    representations = torch.cat([z_i, z_j], dim=0) # (2B, D)
    similarity_matrix = F.cosine_similarity(
        representations.unsqueeze(1), representations.unsqueeze(0), dim=2
    )  # (2B, 2B)
    
    # Create labels (positive pairs are (i, i+B) and (i+B, i))
    labels = torch.arange(2 * B, device=z_i.device)
    labels = (labels + B) % (2 * B)
    
    # Mask out diagonal elements (self-similarity)
    identity_mask = torch.eye(2 * B, device=z_i.device, dtype=torch.bool)
    similarity_matrix_masked = similarity_matrix.masked_fill(identity_mask, -float('inf'))  # (2B, 2B)
    
    # Divide by temperature
    similarity_matrix_masked = similarity_matrix_masked / temperature

    # Create targets: after masking diagonals, the index of the positive sample shifts
    targets = []
    for i in range(2 * B):
        target = labels[i]
        if target > i:
            target -= 1  # Because column i was removed
        targets.append(target)
    targets = torch.tensor(targets, device=z_i.device)

    # Remove self-similarity for cross-entropy
    logits = similarity_matrix[~identity_mask].view(2 * B, -1) / temperature  # (2B, 2B-1)
    
    # Cross-entropy loss
    loss = F.cross_entropy(logits, targets)

    return loss



def barlow_twins_loss(z_a, z_b, lambda_coeff=5e-3):
    """
    Barlow Twins loss.
    Args:
        z_a (torch.Tensor): Embeddings of the first set of augmented views (B, D).
        z_b (torch.Tensor): Embeddings of the second set of augmented views (B, D).
        lambda_coeff (float): Weight for the off-diagonal redundancy reduction term.
    Returns:
        torch.Tensor: Computed Barlow Twins loss.
    """
    B, D = z_a.size()

    # Normalize along batch dimension (so mean is 0, std is 1 for each feature channel)
    z_a_norm = (z_a - z_a.mean(dim=0)) / (z_a.std(dim=0, unbiased=False) + 1e-5) # Add epsilon for stability
    z_b_norm = (z_b - z_b.mean(dim=0)) / (z_b.std(dim=0, unbiased=False) + 1e-5)

    # Cross-correlation matrix
    c = (z_a_norm.T @ z_b_norm) / B  # (D, D)

    # Invariance term (diagonal elements should be 1)
    on_diag = torch.diagonal(c)
    loss_on_diag = ((1 - on_diag)**2).sum()

    # Redundancy reduction term (off-diagonal elements should be 0)
    # Create a mask for off-diagonal elements
    off_diag_mask = ~torch.eye(D, dtype=torch.bool, device=c.device)
    loss_off_diag = (c[off_diag_mask]**2).sum()
    
    loss = loss_on_diag + lambda_coeff * loss_off_diag
    return loss

# TODO: Implement Intra-class and inter-class consistency enhancement if needed.
# This could be a separate loss term or integrated into CDSP logic.
# For example, if labels are available during SSL (semi-supervised or using noisy labels):
# - Intra-class: Encourage representations of same (pseudo) class to be closer.
# - Inter-class: Encourage representations of different (pseudo) classes to be further apart.
# This often involves more complex triplet losses or supervised contrastive loss variants.