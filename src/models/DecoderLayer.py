import torch
import torch.nn as nn
from typing import Optional
from .KV_cache import KVCache
from .GQAttention import GQAttention
from .FeedForward import FeedForward
from .RMSNorm import RMSNorm

class LlamaDecoderLayer(nn.Module):

    def __init__(self,d_model:int,n_heads:int,max_seq_len:int,n_kv_heads:Optional[int] = None,is_flash:bool=True,dropout:float=0.1,rope_base:float = 500000.0,multiple_of:int = 256) -> None:

        super().__init__()

        self.attention = GQAttention(d_model,n_heads,max_seq_len,n_kv_heads,is_flash,dropout,rope_base)
        self.mlp = FeedForward(d_model,multiple_of)
        self.attn_norm = RMSNorm(d_model)
        self.mlp_norm = RMSNorm(d_model)

    def forward(self,x:torch.Tensor,kv_cache:Optional[KVCache]=None,layer_idx:Optional[int]=None) -> torch.Tensor:

        x = x + self.attention(self.attn_norm(x),kv_cache,layer_idx)
        x = x + self.mlp(self.mlp_norm(x))

        return x

