import torch
import torch.nn as nn
import math

def create_embedding_layer(vocab_size: int, d_model: int) -> nn.Embedding:
    """
    Create an embedding layer.
    """
    return nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

def embed_tokens(embedding: nn.Embedding, tokens: torch.Tensor, d_model: int) -> torch.Tensor:
    """
    Convert token indices to scaled embeddings.
    """
    # Đảm bảo tokens là một PyTorch Tensor kiểu số nguyên (long/int64)
    if not isinstance(tokens, torch.Tensor):
        tokens = torch.tensor(tokens, dtype=torch.long)
        
    # 1. Truy xuất các vector từ bảng Embedding
    raw_embeddings = embedding(tokens)
    
    # 2. Phóng to (scale) các vector bằng cách nhân với căn bậc hai của d_model
    scaled_embeddings = raw_embeddings * math.sqrt(d_model)
    
    return scaled_embeddings
