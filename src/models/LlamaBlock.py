import torch
import torch.nn as nn
from typing import Optional
from .InputEmbeddings import Embeddings
from .DecoderLayer import LlamaDecoderLayer
from .RMSNorm import RMSNorm
from .KV_cache import KVCache

class Llama(nn.Module):

    def __init__(self,vocab_size:int,n_layers:int,d_model:int,n_heads:int,max_seq_len:int,n_kv_heads:Optional[int] = None,is_flash:bool=True,dropout:float=0.1,rope_base:float = 500000.0,multiple_of:int = 256,weight_tying:bool=False) -> torch.Tensor:

        super().__init__()

        self.tok_embeddings = Embeddings(vocab_size,d_model)
        self.layers = nn.ModuleList(LlamaDecoderLayer(d_model,n_heads,max_seq_len,n_kv_heads,is_flash,dropout,rope_base,multiple_of) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model,vocab_size,bias = False)

        if weight_tying:

            self.lm_head.weight = self.tok_embeddings.embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self,module:nn.Module) -> None:

        if isinstance(module,nn.Linear):

            nn.init.normal_(module.weight,mean=0.0,std=0.02)

        elif isinstance(module,nn.Embedding):

            nn.init.normal_(module.weight,mean=0.0,std=0.02) 

    def forward(self,x:torch.Tensor,kv_cache:Optional[KVCache]=None) -> torch.Tensor:

        x = self.tok_embeddings(x)

        for layer_idx,layer in enumerate(self.layers):

            x = layer(x,kv_cache,layer_idx)

        x = self.norm(x)
        x = self.lm_head(x)

        return x        
