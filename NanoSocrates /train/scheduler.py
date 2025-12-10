"""
Modulo che implementa la funzione di creazione dello scheuler del learning rate
per i modelli T5 personalizzati.
Utilizza un warmup personalizzato + decrease lineare , durante il warmup
il learning rate cresce per poi , dopo il warmup, decrescere.
"""
import math
from torch.optim.lr_scheduler import LambdaLR

def get_scheduler(optimizer, cfg, total_steps):
    def lr_lambda(current_step):
        warmup_steps = cfg.scheduler_warmup_steps
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)