"""Script nella quale vengono posizionati i valori di configurazione"""
from dataclasses import dataclass
@dataclass
class ModelConfig:
    vocab_size: int = 32000
    d_model: int = 256
    n_heads: int = 4
    n_enc: int = 2
    n_dec: int = 2
    d_ff: int = 1024
    max_len: int = 256
    dropout: float = 0.2
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    mask_prob : float = 0.15
    scheduler_warmup_steps: int = 400
    label_smoothing: float = 0.1
    max_span: int = 3
    early_stopping_patience: int = 6
    grad_clip: float = 1.0

    tasks: list = (
        "Text2RDF",
        "RDF2Text",
        "MASK",
        "CONTINUEDRDF"
    )

    attention_type: str = "standard"
    masking_type: str = "mlm"
    n_latents: int = 32
    seed: int = 42
    num_epochs: int = 5
    positional_trainable: bool = False

