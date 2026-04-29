import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class ProbAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, factor=5):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values):
        B, L_Q, _ = queries.shape
        _, L_K, _ = keys.shape
        H = self.n_heads
        D = self.d_k

        Q = self.query_proj(queries).view(B, L_Q, H, D).transpose(1, 2)
        K = self.key_proj(keys).view(B, L_K, H, D).transpose(1, 2)
        V = self.value_proj(values).view(B, L_K, H, D).transpose(1, 2)

        U_part = min(self.factor * int(math.ceil(math.log(max(L_Q + 1, 2)))), L_Q)
        sample_k = min(self.factor * int(math.ceil(math.log(max(L_K + 1, 2)))), L_K)

        if L_Q > U_part and L_K > sample_k:
            K_sample = K[:, :, torch.randint(0, L_K, (sample_k,)), :]
            Q_K_sample = torch.matmul(Q, K_sample.transpose(-2, -1))
            M = Q_K_sample.max(-1)[0] - Q_K_sample.mean(-1)
            top_idx = torch.topk(M, U_part, dim=-1).indices
            Q_reduce = torch.gather(Q, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, D))
            scores = torch.matmul(Q_reduce, K.transpose(-2, -1)) / math.sqrt(D)
            attn = torch.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            context_reduce = torch.matmul(attn, V)
            context = torch.zeros_like(Q)
            context.scatter_(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, D), context_reduce)
        else:
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)
            attn = torch.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            context = torch.matmul(attn, V)

        context = context.transpose(1, 2).contiguous().view(B, L_Q, -1)
        return self.out_proj(context)


class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = ProbAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class Informer(nn.Module):
    def __init__(
        self,
        c_in=1,
        seq_len=96,
        pred_len=1,
        d_model=32,
        n_heads=4,
        d_ff=64,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.input_proj = nn.Linear(c_in, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 1)
        encoder_layer = InformerEncoderLayer(d_model, n_heads, d_ff, dropout)
        self.encoder = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        B, L, C = x.shape
        x = self.input_proj(x)
        x = self.pos_enc(x)
        for layer in self.encoder:
            x = layer(x)
        x = self.norm(x)
        x = x[:, -1, :]
        out = self.head(x)
        if self.pred_len == 1:
            out = out.squeeze(-1)
        return out
