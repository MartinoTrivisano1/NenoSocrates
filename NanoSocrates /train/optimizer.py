"""
Modulo che fornisce la funzione di creazione dell'ottimizzatore per il training
dei modelli T5(Standard e MLARoPE)
Utilizza AdamW, ottimizzatore consigliato per i Transformer,
con valori di learning rate e weight decay inseriti dalla ModelConfig.
"""
import torch

def get_optimizer(model, cfg):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay
    )
    return optimizer