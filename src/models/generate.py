import time
import torch
from .KV_cache import KVCache


def sample_next_token(logits:torch.Tensor,temperature:float=1.0,top_k:float=None,top_p:float=None):

    if temperature == 0:

        return logits.argmax(dim=-1,keepdim=True)

    logits = logits.float() / temperature

    if top_k is not None:

        kth = torch.topk(logits,min(top_k,logits.size(-1))).values[...,-1:]
        logits = logits.masked_fill(logits < kth,float("-inf"))

    if top_p is not None and top_p < 1.0:

        sorted_logits,sorted_idx = torch.sort(logits,descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = (probs.cumsum(dim=-1) - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove,float("-inf"))
        logits = torch.full_like(logits,float("-inf")).scatter(-1,sorted_idx,sorted_logits)

    return torch.multinomial(torch.softmax(logits,dim=-1),num_samples=1)


@torch.inference_mode()
def generate(model,input_ids,max_new_tokens=128,temperature=1.0,top_k=None,top_p=None,eos_id=None):

    model.eval()

    device = input_ids.device
    B,prompt_len = input_ids.shape
    attn = model.layers[0].attention
    max_len = attn.cos_cache.shape[0]

    assert prompt_len + max_new_tokens <= max_len, "prompt + new tokens exceeds max_seq_len"

    cache = KVCache(len(model.layers),B,max_len,attn.n_kv_heads,attn.head_dim,dtype=next(model.parameters()).dtype,device=device)

    def sync():

        if device.type == "cuda":

            torch.cuda.synchronize()

    finished = torch.zeros(B,dtype=torch.bool,device=device)
    out, stamps = [],[]

    sync()

    start = time.perf_counter()

    logits = model(input_ids,cache)   
                     
    for _ in range(max_new_tokens):

        tok = sample_next_token(logits[:, -1],temperature,top_k,top_p)

        if eos_id is not None:

            tok = torch.where(finished[:,None],torch.full_like(tok,eos_id),tok)
            finished |= tok.squeeze(-1) == eos_id

        out.append(tok)

        sync()

        stamps.append(time.perf_counter())                 

        if eos_id is not None and finished.all():

            break

        logits = model(tok, cache)                         

    n = len(stamps)
    itl = [b - a for a, b in zip(stamps,stamps[1:])]
    stats = {
        "ttft_s": stamps[0] - start,                                   
        "itl_s": itl,                                                  
        "tpot_s": (stamps[-1] - stamps[0]) / (n - 1) if n > 1 else 0,  
        "throughput_tok_s": B * n / (stamps[-1] - start),              
        "new_tokens": n,
    }
    return torch.cat([input_ids,*out],dim=1),stats