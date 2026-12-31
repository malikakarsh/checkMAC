"""Decoder-only transformer for autoregressive image generation."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 2048
BOS_TOKEN = VOCAB_SIZE   # beginning of sequence
GRID_SIZE = 24           # patches per image side
SEQ_LEN = GRID_SIZE**2


class TransformerBlock(nn.Module):
    """Pre-norm causal self-attention followed by a feed-forward network."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n_heads, self.dropout_rate = n_heads, dropout
        self.attn_norm, self.mlp_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(batch, seq_len, 3, self.n_heads, d_model // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        # WHY: the causal mask stops a position from seeing the tokens it must predict
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout_rate if self.training else 0.0)
        x = x + self.dropout(self.attn_out(attn.transpose(1, 2).reshape(batch, seq_len, d_model)))
        return x + self.dropout(self.mlp(self.mlp_norm(x)))


class ImageTransformer(nn.Module):
    def __init__(self, d_model=128, n_layers=6, n_heads=4, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB_SIZE + 1, d_model)
        self.row_embedding = nn.Embedding(GRID_SIZE, d_model)
        self.col_embedding = nn.Embedding(GRID_SIZE, d_model)
        self.blocks = nn.Sequential(*[TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, tokens):
        """Return next-token logits (batch, seq_len, VOCAB_SIZE)."""
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = (self.token_embedding(tokens)
             + self.row_embedding(positions // GRID_SIZE)
             + self.col_embedding(positions % GRID_SIZE))
        x = self.final_norm(self.blocks(x))
        # WHY: sharing the embedding with the output layer saves 262,144 parameters of flash
        return F.linear(x, self.token_embedding.weight[:VOCAB_SIZE])

    @torch.no_grad()
    def generate(self, n_images, temperature=1.0, top_k=200):
        """Sample complete token sequences, one token at a time."""
        self.eval()
        tokens = torch.full((n_images, 1), BOS_TOKEN, device=self.token_embedding.weight.device)
        for _ in range(SEQ_LEN):
            logits = self(tokens)[:, -1] / temperature
            threshold = logits.topk(top_k).values[:, -1:]
            probs = logits.masked_fill(logits < threshold, float("-inf")).softmax(-1)
            tokens = torch.cat([tokens, torch.multinomial(probs, 1)], 1)
        return tokens[:, 1:]
