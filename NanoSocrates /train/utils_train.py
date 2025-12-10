"""
Modulo di utilità per fissare i seed dei generatori pseudo-casuali,
al fine di garantire la riproducibilità dei risultati in tutti i
componenti del framework.
"""
import torch
import random
import numpy as np
from config import ModelConfig

cfg = ModelConfig()
def set_seed(seed: int = cfg.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


