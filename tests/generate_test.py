import torch
from src.models.generate import generate
from src.models.LlamaBlock import Llama

ids = torch.randint(0,1000,(1, 32),device="cpu")
model = Llama(8192,8,512,8,512,n_kv_heads=2,dropout=0.0).eval()
generate(model,ids,max_new_tokens=8)                    
_,s = generate(model,ids, 128,temperature=0.8,top_k=50,top_p=0.9)

print(f"TTFT {s['ttft_s']*1e3:.1f} ms | TPOT {s['tpot_s']*1e3:.2f} ms | "
      f"p50 ITL {sorted(s['itl_s'])[len(s['itl_s'])//2]*1e3:.2f} ms | "
      f"{s['throughput_tok_s']:.1f} tok/s")