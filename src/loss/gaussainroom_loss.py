# File: src/loss/gaussianroom_loss.py
# New loss functions for SDF guidance

import torch
import torch.nn as nn
import torch.nn.functional as F

class GaussianRoomLoss(nn.Module):
    """Combined loss for GaussianRoom integration"""
    
    def __init__(
        self,
        lambda_sdf: float = 0.1,
        lambda_normal: float = 0.05,
        lambda_edge: float = 0.02,
        lambda_eikonal: float = 0.01,
    ):
        super().__init__()
        self.lambda_sdf = lambda_sdf
        self.lambda_normal = lambda_normal
        self.lambda_edge = lambda_edge
        self.lambda_eikonal = lambda_eikonal
    
    def sdf_loss(self, sdf_pred, depth_gt, K, poses):
        """
        Supervise SDF using GT depth
        Convert depth to SDF-like supervision
        """
        # This is simplified - actual implementation needs proper depth-to-SDF conversion
        # The SDF should be 0 at the surface (depth) and negative/positive away from it
        loss = torch.tensor(0.0, device=sdf_pred.device)
        if depth_gt is not None:
            # Simplified SDF supervision
            loss = F.mse_loss(sdf_pred.abs(), torch.zeros_like(sdf_pred))
        return loss
    
    def normal_consistency_loss(self, pred_normals, rendered_normals):
        """Enforce consistency between predicted and rendered normals"""
        if pred_normals is None or rendered_normals is None:
            return torch.tensor(0.0)
        
        # Cosine similarity loss
        loss = 1 - F.cosine_similarity(pred_normals, rendered_normals, dim=1)
        return loss.mean()
    
    def edge_aware_loss(self, pred_edges, rendered_depth):
        """Encourage Gaussians to align with edge predictions"""
        if pred_edges is None or rendered_depth is None:
            return torch.tensor(0.0)
        
        # Compute depth gradients
        depth_grad_x = torch.abs(rendered_depth[:, :, :, 1:] - rendered_depth[:, :, :, :-1])
        depth_grad_y = torch.abs(rendered_depth[:, :, 1:, :] - rendered_depth[:, :, :-1, :])
        
        # Pad to match edge map size
        depth_grad_x = F.pad(depth_grad_x, (0, 1, 0, 0))
        depth_grad_y = F.pad(depth_grad_y, (0, 0, 0, 1))
        depth_edges = torch.sqrt(depth_grad_x**2 + depth_grad_y**2)
        
        # Match edges to predicted edges
        loss = F.mse_loss(depth_edges, pred_edges)
        return loss
    
    def eikonal_loss(self, sdf_gradients):
        """Eikonal regularization: |∇SDF| = 1"""
        if sdf_gradients is None:
            return torch.tensor(0.0)
        
        gradient_norm = sdf_gradients.norm(2, dim=-1)
        loss = ((gradient_norm - 1) ** 2).mean()
        return loss
    
    def forward(self, sdf_outputs, targets):
        """
        Args:
            sdf_outputs: Dict from GaussianRoomDecoder
            targets: Dict with GT data (depth, normals if available)
        Returns:
            total_loss: Combined loss
            loss_dict: Individual loss components
        """
        loss_dict = {}
        
        # SDF loss
        if 'sdf' in sdf_outputs:
            loss_dict['sdf'] = self.lambda_sdf * self.sdf_loss(
                sdf_outputs['sdf'],
                targets.get('depth'),
                targets.get('K'),
                targets.get('poses'),
            )
        
        # Normal consistency loss
        if 'pred_normals' in sdf_outputs:
            loss_dict['normal'] = self.lambda_normal * self.normal_consistency_loss(
                sdf_outputs['pred_normals'],
                targets.get('rendered_normals'),
            )
        
        # Edge-aware loss
        if 'pred_edges' in sdf_outputs:
            loss_dict['edge'] = self.lambda_edge * self.edge_aware_loss(
                sdf_outputs['pred_edges'],
                targets.get('rendered_depth'),
            )
        
        # Eikonal regularization
        if 'sdf_gradients' in sdf_outputs:
            loss_dict['eikonal'] = self.lambda_eikonal * self.eikonal_loss(
                sdf_outputs['sdf_gradients']
            )
        
        total_loss = sum(loss_dict.values())
        return total_loss, loss_dict