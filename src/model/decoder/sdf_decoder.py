# File: src/model/decoder/sdf_decoder.py
# New file to add SDF prediction capability

import torch
import torch.nn as nn
from einops import rearrange

class SDFDecoder(nn.Module):
    """Neural SDF decoder for guiding Gaussian distribution"""
    
    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 8,
        skip_connections: list = [4],
    ):
        super().__init__()
        self.skip_connections = skip_connections
        
        # MLP layers for SDF prediction
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            if i == 0:
                layer = nn.Linear(feature_dim + 3, hidden_dim)  # +3 for xyz coords
            elif i in skip_connections:
                layer = nn.Linear(hidden_dim + feature_dim + 3, hidden_dim)
            else:
                layer = nn.Linear(hidden_dim, hidden_dim)
            self.layers.append(layer)
        
        # Output layers
        self.sdf_out = nn.Linear(hidden_dim, 1)  # SDF value
        self.feature_out = nn.Linear(hidden_dim, feature_dim)
        
        self.activation = nn.ReLU()
    
    def forward(self, points, features):
        """
        Args:
            points: (B, N, 3) - 3D points to query
            features: (B, N, C) - per-point features from encoder
        Returns:
            sdf: (B, N, 1) - signed distance values
            geo_features: (B, N, C) - geometric features
        """
        x = torch.cat([points, features], dim=-1)
        input_pts_feat = x
        
        for i, layer in enumerate(self.layers):
            if i in self.skip_connections and i > 0:
                x = torch.cat([x, input_pts_feat], dim=-1)
            x = layer(x)
            x = self.activation(x)
        
        sdf = self.sdf_out(x)
        geo_features = self.feature_out(x)
        
        return sdf, geo_features