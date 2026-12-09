import torch
import torch.nn as nn

class GELU(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):

        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))

class LayerNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()

        self.epsilon = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim, dtype=torch.float32))
        self.shift = nn.Parameter(torch.zeros(emb_dim, dtype=torch.float32))

    def forward(self, x):

        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True)
        norm_x = (x - mean) / torch.sqrt(self.epsilon + var)

        return self.scale * norm_x + self.shift

class FeedForward(nn.Module):
    def __init__(self, cfg):
        
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"], dtype=torch.float32),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"], dtype=torch.float32)
        )

    def forward(self, x):
        return self.layers(x)
    

class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):

        super().__init__()

        assert num_heads > 0, "num_heads must be greater than 0"
        assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"

        self.d_in = d_in
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = self.d_out // self.num_heads

        self.Query = nn.Linear(d_in, d_out, bias=qkv_bias, dtype=torch.float32)
        self.Key = nn.Linear(d_in, d_out, bias=qkv_bias, dtype=torch.float32)
        self.Value = nn.Linear(d_in, d_out, bias=qkv_bias, dtype=torch.float32)

        self.out_proj = nn.Linear(d_in, d_out, dtype=torch.float32) # Optional
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        B, num_tokens, d_in = x.shape
        
        query = self.Query(x)
        key = self.Key(x)
        value = self.Value(x)                                                               # (16, 1024, 768)

        query = query.contiguous().view(B, num_tokens, self.num_heads, self.head_dim)
        key = key.contiguous().view(B, num_tokens, self.num_heads, self.head_dim)
        value = value.contiguous().view(B, num_tokens, self.num_heads, self.head_dim)       # (16, 1024, 12, 64)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)                                                       # (16, 12, 1024, 64)

        attn_scores = query @ key.transpose(2, 3)                                           # (16, 12, 1024, 1024)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / (key.shape[-1] ** 0.5), dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ value                                                  # (16, 12, 1024, 64)
        context_vec = context_vec.transpose(1, 2)                                           # (16, 1024, 12, 64)
        context_vec = context_vec.contiguous().view(B, num_tokens, self.d_out)              # (16, 1024, 768)
        context_vec = self.out_proj(context_vec)

        return context_vec
    

class TransformerBlock(nn.Module):

    def __init__(self, cfg):

        super().__init__()

        self.ln1 = LayerNorm(cfg["emb_dim"])
        self.attn = MultiHeadAttention(
            d_in = cfg["emb_dim"],
            d_out = cfg["emb_dim"],
            context_length = cfg["context_length"],
            num_heads = cfg["n_heads"],
            dropout = cfg["drop_rate"],
            qkv_bias = cfg["qkv_bias"]
        )

        self.ln2 = LayerNorm(cfg["emb_dim"])
        self.ffn = FeedForward(cfg)
        self.drop_skip = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        
        skip = x
        x = self.ln1(x)
        x = self.attn(x)
        x = self.drop_skip(x)
        x = x + skip

        skip = x
        x = self.ln2(x)
        x = self.ffn(x)
        x = self.drop_skip(x)
        x = x + skip

        return x
    

class GPT(nn.Module):

    def __init__(self, cfg):

        super().__init__()

        self.tkn_embedding = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=torch.float32)
        self.pos_embedding = nn.Embedding(cfg["context_length"], cfg["emb_dim"], dtype=torch.float32)
        self.dropout = nn.Dropout(cfg["drop_rate"])

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.ln = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=torch.float32)

    def forward(self, batch_idx):
        
        B, seq_len = batch_idx.shape
        tkn_emb = self.tkn_embedding(batch_idx)
        pos_emb = self.pos_embedding(torch.arange(seq_len, device=batch_idx.device))

        x = tkn_emb + pos_emb
        x = self.dropout(x)
        x = self.transformer_blocks(x)
        x = self.ln(x)
        logits = self.out_head(x)
        return logits