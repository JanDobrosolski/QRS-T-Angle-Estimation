import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from models.layers import unetConv
from models.init_weights import init_weights

def masked_regression_loss(pred, target, mask, reduction="mean"):
    loss = F.mse_loss(pred, target, reduction="none")
    loss = loss * mask
    if reduction == "mean":
        return loss.sum() / (mask.sum() + 1e-8)
    return loss


class VCGtoAngleGranular(nn.Module):
    def __init__(self,
                 input_channels: int = 3,
                 base_filter: int = 128,
                 cnn_out_channels: int = 256,
                 lstm_hidden_size: int = 384,
                 max_angles: int = 9,
                 normalized: bool = True):
        super().__init__()
        self.max_angles = max_angles
        self.normalized = normalized

        # === CNN Feature Extractor ===
        self.conv1 = unetConv(input_channels, base_filter, is_batchnorm=True)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = unetConv(base_filter, base_filter * 2, is_batchnorm=True)
        self.downsample2 = nn.Conv1d(base_filter * 2, base_filter * 2, kernel_size=3, stride=2, padding=1)

        self.conv3 = unetConv(base_filter * 2, cnn_out_channels, is_batchnorm=True)
        self.pool3 = nn.MaxPool1d(kernel_size=2)

        # === Bidirectional LSTM ===
        self.bilstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=3,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        lstm_out_dim = lstm_hidden_size * 2

        # === Dropout Layer ===
        self.dropout = nn.Dropout(p=0.3)

        # === Angle Head ===
        self.angle_head = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(lstm_hidden_size, max_angles),
            nn.Sigmoid() if normalized else nn.Identity()
        )

        # === Count Head (Classification version) ===
        self.count_head = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(lstm_hidden_size, max_angles + 1)  # +1 to include count = 0
        )

        # === Weight Initialization ===
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.BatchNorm1d, nn.Linear)):
                init_weights(m, init_type='kaiming')

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x (Tensor): shape (B, 3, T)

        Returns:
            angles:       (B, max_angles)      - normalized or raw
            count_logits: (B, max_angles + 1)  - classification logits
        """
        x = self.pool1(self.conv1(x))           # -> (B, base_filter, T/2)
        x = self.downsample2(self.conv2(x))     # -> (B, base_filter*2, T/4)
        x = self.pool3(self.conv3(x))           # -> (B, cnn_out_channels, T/8)

        x = x.permute(0, 2, 1)                  # (B, T', C)

        lstm_out, (h_n, _) = self.bilstm(x)
        final_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)  # (B, 2*hidden)
        final_hidden = self.dropout(final_hidden)

        angles = self.angle_head(final_hidden)              # (B, max_angles)
        count_logits = self.count_head(final_hidden)        # (B, max_angles + 1)

        return angles, count_logits
