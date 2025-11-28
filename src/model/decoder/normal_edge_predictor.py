import torch
import torch.nn as nn
import torch.nn.functional as F

class MonocularPriorPredictor(nn.Module):
    """Predict normal maps and edge maps from image features"""
    
    def __init__(self, feature_dim: int = 512):
        super().__init__()
        
        # Normal prediction branch
        self.normal_conv = nn.Sequential(
            nn.Conv2d(feature_dim, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 3, 3, padding=1),
        )
        
        # Edge prediction branch
        self.edge_conv = nn.Sequential(
            nn.Conv2d(feature_dim, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, 3, padding=1),
            nn.Sigmoid(),
        )
    
    def forward(self, features):
        """
        Args:
            features: (B, C, H, W) - image features
        Returns:
            normals: (B, 3, H, W) - predicted normal maps
            edges: (B, 1, H, W) - predicted edge maps
        """
        normals = self.normal_conv(features)
        normals = F.normalize(normals, dim=1)  # Unit normals
        
        edges = self.edge_conv(features)
        
        return normals, edges