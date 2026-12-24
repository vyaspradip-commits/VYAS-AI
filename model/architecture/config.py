from dataclasses import dataclass
@dataclass
class VyasConfig:
    model_name: str = "Vyas Transformer"
    version: str = "0.1.0"
    vocab_size: int = 8000
    context_length: int = 256
    embedding_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    feedforward_multiplier: int = 4
    dropout: float = 0.1
    pad_token_id: int = 0
    unk_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3
    def validate(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if self.context_length <= 0:
            raise ValueError("context_length must be positive.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if self.feedforward_multiplier <= 0:
            raise ValueError("feedforward_multiplier must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1.")
        special_ids = [
            self.pad_token_id,
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id,
        ]
        if len(set(special_ids)) != len(special_ids):
            raise ValueError("Special token IDs must be unique.")
        if any(token_id < 0 or token_id >= self.vocab_size for token_id in special_ids):
            raise ValueError("Special token IDs must be within vocabulary range.")
if __name__ == "__main__":
    config = VyasConfig()
    config.validate()
    print("Vyas AI configuration loaded successfully.")
    print(config)