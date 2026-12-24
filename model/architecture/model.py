import torch
import torch.nn as nn
import torch.nn.functional as F
from model.architecture.config import VyasConfig
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that connot access future tokens."""
    def __init__(self, config: VyasConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.embedding_dim = config.embedding_dim
        self.qkv = nn.Linear(
            config.embedding_dim,
            3 * config.embedding_dim
        )
        self.output_projection = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        causal_mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            )
        )
        self.register_buffer(
            "causal_mask",
            causal_mask,
            persistent=False
        )
    def forward(self, x):
        batch_size, sequence_length, _ = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1,4).unbind(0)
        attention_scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        )
        attention_scores = attention_scores / (self.head_dim ** 0.5)
        mask = self.causal_mask[
            :sequence_length,
            :sequence_length
        ]
        attention_scores = attention_scores.masked_fill(
            ~mask,
            torch.finfo(attention_scores.dtype).min
        )
        attention_weights = F.softmax(
            attention_scores,
            dim = -1
        )
        attention_weights = self.attention_dropout(
            attention_weights
        )
        output=torch.matmul(attention_weights, v)
        output=output.transpose(1, 2).contiguous()
        output=output.reshape(
            batch_size,
            sequence_length,
            self.embedding_dim
        )
        output = self.output_projection(output)
        return self.residual_dropout(output)

class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    def __init__(self, config: VyasConfig):
        super().__init__()
        hidden_dim = (config.embedding_dim * config.feedforward_multiplier)
        self.network = nn.Sequential(
            nn.Linear(config.embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.embedding_dim),
            nn.Dropout(config.dropout)
        )
    def forward(self, x):
        return self.network(x)

class TransformerBlock(nn.Module):
    """Pre-normalized Transformer decoder block."""
    def __init__(self, config: VyasConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feedforward_norm = nn.LayerNorm(config.embedding_dim)
        self.feedforward = FeedForward(config)
    def forward(self, x):
        x = x+self.attention(self.attention_norm(x))
        x = x+self.feedforward(self.feedforward_norm(x))
        return x

class VyasTransformer(nn.Module):
    """Original randomly initialized Vyas decoder-only Transformer."""
    def __init__(self, config: VyasConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )
        self.position_embedding = nn.Embedding(
           config.context_length,
           config.embedding_dim
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.output_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )
        self.apply(self._initialize_weights)
    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    def forward(self, input_ids):
        if input_ids.ndim !=2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length].")
        batch_size, sequence_length = input_ids.shape
        if sequence_length == 0:
            raise ValueError("Input sequence cannot be empty.")
        if sequence_length > self.config.context_length:
            raise ValueError("Input sequence exceeds the configured context length.")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("Input contains an invalid token ID.")
        positions = torch.arange(sequence_length, device=input_ids.device)
        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)
        x = token_vectors + position_vectors.unsqueeze(0)
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.output_head(x)
        return logits
    def count_parameters(self):
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

if __name__ == "__main__":
    torch.manual_seed(42)
    config = VyasConfig()
    model = VyasTransformer(config)
    sample_input = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 16),
        dtype=torch.long
    )
    model.eval()
    with torch.no_grad():
        output = model(sample_input)

    print("Vyas Transformer initialized successfully.")
    print("Input shape:", tuple(sample_input.shape))
    print("Output shape:", tuple(output.shape))
    print("Trainable parameters:", f"{model.count_parameters():,}")
    print("Device:", next(model.parameters()).device)
    print("Pretrained weight: None")