import math
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding)) if padding > 0 else nn.Identity()
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, C = x.shape
        x = x.permute(0, 2, 1)
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        B_p, C_p, num_patches, P = x.shape
        x = x.reshape(B_p * C_p, num_patches, P)
        x = self.value_embedding(x)
        x = self.dropout(x)
        x = x.reshape(B_p, num_patches * C_p, -1) if C_p > 1 else x
        return x, num_patches


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class FlattenHead(nn.Module):
    def __init__(self, nf, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class PatchTST(nn.Module):
    def __init__(
        self,
        c_in=1,
        seq_len=96,
        pred_len=1,
        patch_len=16,
        stride=8,
        d_model=32,
        n_heads=4,
        d_ff=64,
        num_layers=2,
        dropout=0.1,
        head_dropout=0.1,
        padding_patch=True,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        padding = patch_len - stride if padding_patch else 0

        self.patch_embedding = PatchEmbedding(d_model, patch_len, stride, padding, dropout)
        num_patches = int((seq_len + padding - patch_len) / stride + 1)
        self.num_patches = num_patches
        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.head = FlattenHead(num_patches * d_model, pred_len, head_dropout)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        B, L, C = x.shape
        x, num_patches = self.patch_embedding(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        x = x.reshape(B, -1)
        x = self.head(x.unsqueeze(1)).squeeze(1)
        return x
