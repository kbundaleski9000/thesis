import torch
import torch.nn as nn

import torch
import torch.nn as nn

class LeaderIncentiveNet(nn.Module):
    """
    Single shared CNN that produces a SINGLE theta map applied to all K groups.
    Input:  (B, 3*K, rows, cols) — usually B=1
    Output: (rows, cols) — a single shared incentive map
    """
    def __init__(self, rows, cols, K):
        super().__init__()
        self.K = K
        self.rows = rows
        self.cols = cols
        
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3 * K, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16,    16, kernel_size=3, padding=1), nn.ReLU()
        )
        
        # Kept at 1 channel output
        self.final_conv = nn.Conv2d(16, 1, kernel_size=1)
        self.activation = nn.Sigmoid()

    def forward(self, x):   
        # x shape: (B, 3*K, rows, cols) — e.g., (1, 6, 4, 4)
        
        features = self.feature_extractor(x)  # Shape: (B, 16, rows, cols)
        out = self.final_conv(features)       # Shape: (B, 1, rows, cols)
        out = self.activation(out)            # Shape: (B, 1, rows, cols)
        
        # Negate the incentive values
        negated_out = -out
        
        # Reshape to 2D grid: (rows, cols)
        # We use .view() or .reshape() on the spatial dimensions dynamically
        return negated_out.view(self.rows, self.cols)