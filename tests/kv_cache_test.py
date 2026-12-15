import torch
from src.models.KV_cache import KVCache

def kv_cache_test():

    L,B,S,N_KV,D = 6,4,64,2,16
    kv_cache_model = KVCache(L,B,S,N_KV,D,dtype=torch.float32,device='cpu')
    keys = torch.randn(B,N_KV,10,D)
    values = torch.randn(B,N_KV,10,D)
    prefill_keys,prefill_values,start = kv_cache_model.update(0,keys,values)
    print(keys.shape,prefill_keys.shape)

    assert start == 0
    assert torch.equal(prefill_keys,keys)
    assert torch.equal(prefill_values,values)    

if __name__ == "__main__":

    kv_cache_test()
    print("passed")    


