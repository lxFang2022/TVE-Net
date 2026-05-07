import math

import torch
import torch.nn as nn
from einops import rearrange
from monai.networks.blocks.unetr_block import UnetrUpBlock


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.0, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CrossAttentionBlock(nn.Module):
    def __init__(self, hidden_size, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, key, value):
        out, _ = self.attn(query, key, value, need_weights=False)
        out = self.norm(out)
        return self.dropout(out)


class GuideTxtDecoderLayer(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super().__init__()
        self.in_channels = in_channels
        self.norm = nn.LayerNorm(in_channels)
        self.txt_pos = PositionalEncoding(in_channels)
        self.vis_pos = PositionalEncoding(in_channels)
        self.cross_attn = CrossAttentionBlock(in_channels, num_heads=num_heads)
        self.scale = nn.Parameter(torch.tensor(0.01), requires_grad=True)

    def forward(self, txt, vis):
        txt2 = self.norm(txt)
        query = self.txt_pos(txt2)
        key = self.vis_pos(vis)
        out = self.cross_attn(query=query, key=key, value=vis)
        return txt + self.scale * out


class GuideDecoderLayer(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super().__init__()
        self.in_channels = in_channels
        self.self_norm = nn.LayerNorm(in_channels)
        self.cross_norm = nn.LayerNorm(in_channels)
        self.vis_pos = PositionalEncoding(in_channels)
        self.txt_pos = PositionalEncoding(in_channels)
        self.self_attn = nn.MultiheadAttention(in_channels, num_heads=1, dropout=0.1, batch_first=True)
        self.cross_attn = CrossAttentionBlock(in_channels, num_heads=num_heads)
        self.beta = nn.Parameter(torch.tensor(0.01), requires_grad=True)
        self.scale = nn.Parameter(torch.tensor(0.01), requires_grad=True)

    def forward(self, vis, txt):
        vis2 = self.self_norm(vis)
        vis2 = self.vis_pos(vis2)
        vis2, _ = self.self_attn(vis2, vis2, vis, need_weights=False)
        vis = vis + vis2

        vis2 = self.cross_norm(vis)
        bias = vis2.mean(dim=1, keepdim=True)
        query = self.vis_pos(vis2 + self.beta * bias)
        key = self.txt_pos(txt)
        out = self.cross_attn(query=query, key=key, value=txt)
        return vis + self.scale * out


class GuideDecoder(nn.Module):
    def __init__(self, in_channels, out_channels, spatial_size, text_len):
        super().__init__()
        self.guide_layer = GuideDecoderLayer(in_channels)
        self.guide_txtlayer = GuideTxtDecoderLayer(in_channels)
        self.spatial_size = spatial_size
        self.decoder = UnetrUpBlock(2, in_channels, out_channels, 3, 2, norm_name="BATCH")

    def forward(self, vis, skip_vis, txt):
        if txt is not None:
            txt1 = self.guide_txtlayer(txt, vis)
            txt = txt + txt1
            vis = self.guide_layer(vis, txt)

        vis = rearrange(vis, "B (H W) C -> B C H W", H=self.spatial_size, W=self.spatial_size)
        skip_vis = rearrange(skip_vis, "B (H W) C -> B C H W", H=self.spatial_size * 2, W=self.spatial_size * 2)
        output = self.decoder(vis, skip_vis)
        return rearrange(output, "B C H W -> B (H W) C")


