import numpy as np
from datasets import load_dataset

def prepare(tokenizer,eos_id:str,split:str="train",out_path:str="train.bin"):

    ds = load_dataset("roneneldan/TinyStories",split="train" if split == "train" else "validation")
    ids = []

    for ex in ds:

        ids.extend(tokenizer.encode(ex["text"]))
        ids.append(eos_id)
                             
    np.array(ids,dtype=np.uint16).tofile(out_path)

    print(f"{out_path}:{len(ids):,} tokens")