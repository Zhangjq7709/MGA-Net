import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class multimodal_attention(nn.Module):
    """
    Dot-product attention mechanism
    """
    def __init__(self, attention_dropout=0.5):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, scale=None, attn_mask=None):
        attention = torch.matmul(q, k.transpose(-2, -1))
        if scale:
            attention = attention * scale
        if attn_mask is not None:
            attention = attention.masked_fill(attn_mask, -np.inf)
        attention = self.softmax(attention)
        attention = self.dropout(attention)
        attention = torch.matmul(attention, v)
        return attention


class MultiHeadAttentionWithElementwiseGate(nn.Module):
    def __init__(self, model_dim=256, num_heads=8, dropout=0.5,use_gate=True):
        super().__init__()
        self.model_dim = model_dim
        self.dim_per_head = model_dim // num_heads
        self.num_heads = num_heads
        self.use_gate=use_gate
        self.linear_k = nn.Linear(1, self.dim_per_head * num_heads, bias=False)
        self.linear_v = nn.Linear(1, self.dim_per_head * num_heads, bias=False)
        self.linear_q = nn.Linear(1, self.dim_per_head * num_heads, bias=False)

        self.dot_product_attention = multimodal_attention(dropout)
        self.linear_final = nn.Linear(model_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)
        if self.use_gate:
            # elementwise gate: 每个头每个维度一个参数
            self.elementwise_gate = nn.Parameter(torch.ones(num_heads, self.dim_per_head))

    def forward(self, query, key, value, attn_mask=None):
        residual = query
        query = query.unsqueeze(-1)
        key = key.unsqueeze(-1)
        value = value.unsqueeze(-1)

        # linear projection
        key = self.linear_k(key)
        value = self.linear_v(value)
        query = self.linear_q(query)

        # split by heads
        key = key.view(-1, self.num_heads, self.model_dim, self.dim_per_head)
        value = value.view(-1, self.num_heads, self.model_dim, self.dim_per_head)
        query = query.view(-1, self.num_heads, self.model_dim, self.dim_per_head)

        # scaled dot product attention
        scale = (key.size(-1)) ** -0.5
        attn_output = self.dot_product_attention(query, key, value, scale, attn_mask)

        if self.use_gate:
            # apply elementwise gate (sigmoid 激活)
            gate = torch.sigmoid(self.elementwise_gate).view(1, self.num_heads, 1, self.dim_per_head)
            attn_output = attn_output * gate

        # merge heads
        attn_output = attn_output.view(-1, self.model_dim, self.dim_per_head * self.num_heads)
        output = self.linear_final(attn_output).squeeze(-1)
        output = self.dropout(output)
        output = self.layer_norm(residual + output)

        return output


"""VIT FFN SwiGLU"""
class PositionalWiseFeedForward(nn.Module):
    """
    SwiGLU version of Transformer FFN
    """
    def __init__(self, model_dim=256, ffn_dim=2048, dropout=0.5):
        super(PositionalWiseFeedForward, self).__init__()
        # SwiGLU 两个线性分支
        self.w1 = nn.Linear(model_dim, ffn_dim)   # gate branch
        self.w3 = nn.Linear(model_dim, ffn_dim)   # value branch
        self.w2 = nn.Linear(ffn_dim, model_dim)   # output projection

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        residual = x

        # SwiGLU 激活
        x = F.silu(self.w1(x)) * self.w3(x)   # element-wise gate
        x = self.w2(x)

        x = self.dropout(x)
        x += residual
        x = self.layer_norm(x)

        return x
