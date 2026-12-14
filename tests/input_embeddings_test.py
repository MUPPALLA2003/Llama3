import torch
from src.models.InputEmbeddings import Embeddings

def input_embeddings_shape():

    vocab_size = 128
    d_model = 32
    batch = 4
    seq_len = 16
    input_ids = torch.randint(0,vocab_size,(batch,seq_len))
    model = Embeddings(vocab_size,d_model)

    out = model(input_ids)
    print(out)
    print(out.shape)

    assert out.shape == (batch,seq_len,d_model),"got {out.shape}"
    assert out.dtype == torch.float32

if __name__ == "__main__":

    input_embeddings_shape()