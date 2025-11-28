# File: src/model/decoder/gaussianroom_decoder.py
# Modified decoder integrating SDF guidance

import torch
import torch.nn as nn
from .sdf_decoder import SDFDecoder
from .normal_edge_predictor import MonocularPriorPredictor
from ..encoder.visualization.encoder_visualizer_epipolar_cfg import EncoderVisualizerEpipolarCfg

class GaussianRoomDecoder(nn.Module):
    """Decoder that integrates SDF guidance with Gaussian prediction"""
    
    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_layers: int = 4,
        skip_connections: list = [],
        # SDF-specific parameters
        enable_sdf: bool = True,
        sdf_threshold: float = 0.02,  # Distance threshold for pruning
        densify_grad_threshold: float = 0.0002,
    ):
        super().__init__()
        
        self.enable_sdf = enable_sdf
        self.sdf_threshold = sdf_threshold
        self.densify_grad_threshold = densify_grad_threshold
        
        # Original pixelSplat decoder layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                layer = nn.Linear(d_in, d_out)
            elif i in skip_connections:
                layer = nn.Linear(d_out + d_in, d_out)
            else:
                layer = nn.Linear(d_out, d_out)
            self.layers.append(layer)
        
        # SDF components
        if enable_sdf:
            self.sdf_decoder = SDFDecoder(
                feature_dim=d_out,
                hidden_dim=256,
                num_layers=8,
            )
            self.monocular_prior = MonocularPriorPredictor(feature_dim=d_out)
        
        self.activation = nn.ReLU()
    
    def sdf_guided_sampling(self, means, sdf_values, features):
        """
        Guide Gaussian sampling based on SDF values
        
        Args:
            means: (B, N, 3) - predicted Gaussian means
            sdf_values: (B, N, 1) - SDF values at means
            features: (B, N, C) - features at means
        Returns:
            filtered_means: Gaussians near surface (|SDF| < threshold)
            new_means: Additional Gaussians for global densification
        """
        batch_size, num_points = means.shape[:2]
        
        # Filter Gaussians near surface
        near_surface = (sdf_values.abs() < self.sdf_threshold).squeeze(-1)
        
        # Global densification: sample new points where SDF ~ 0
        # Find zero-crossing regions for new Gaussian placement
        new_means = []
        for b in range(batch_size):
            sdf_b = sdf_values[b].squeeze(-1)
            means_b = means[b]
            
            # Sample points near zero-crossing
            zero_crossing_mask = (sdf_b.abs() < self.sdf_threshold * 2) & (~near_surface[b])
            if zero_crossing_mask.sum() > 0:
                new_means.append(means_b[zero_crossing_mask])
        
        return near_surface, new_means
    
    def forward(self, x, image_features=None):
        """
        Args:
            x: Input features for Gaussian prediction
            image_features: (B, C, H, W) - Image features for prior prediction
        Returns:
            gaussians: Predicted Gaussian parameters
            sdf_outputs: Dict with SDF values, normals, edges (if enabled)
        """
        # Standard pixelSplat decoding
        input_x = x
        for i, layer in enumerate(self.layers):
            if i > 0 and i in self.skip_connections:
                x = torch.cat([x, input_x], dim=-1)
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        
        gaussian_params = x
        sdf_outputs = {}
        
        # SDF-guided processing
        if self.enable_sdf and self.training:
            # Extract Gaussian means from parameters
            # Assuming first 3 channels are xyz positions
            means = gaussian_params[..., :3]
            features = gaussian_params[..., 3:]
            
            # Predict SDF values
            sdf_values, geo_features = self.sdf_decoder(means, features)
            
            # SDF-guided filtering and densification
            near_surface, new_means = self.sdf_guided_sampling(
                means, sdf_values, features
            )
            
            # Predict monocular priors
            if image_features is not None:
                pred_normals, pred_edges = self.monocular_prior(image_features)
            else:
                pred_normals, pred_edges = None, None
            
            sdf_outputs = {
                'sdf': sdf_values,
                'near_surface_mask': near_surface,
                'new_means': new_means,
                'geo_features': geo_features,
                'pred_normals': pred_normals,
                'pred_edges': pred_edges,
            }
        
        return gaussian_params, sdf_outputs