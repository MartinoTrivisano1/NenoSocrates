"""
Questo script è un file a se stante che realiza la fase di ottimizzazione iperparametrica , l'obiettivo è individuare la
combinazione di iperparametri che minimzza la perdita attraverso la libreria Optuna.
Optuna è un framework di ottimizzazione automatica basato su metodi di ricerca bayesiana.
"""
import torch
import optuna
from tokenizers import Tokenizer
from tqdm import tqdm
import os
import json
import path
from config import ModelConfig
from models.model_t5_standard import T5Standard
from models.model_t5_mla_rope import T5_MLA_RoPE
from train.datamodule import get_dataloaders
from train.optimizer import get_optimizer
from train.scheduler import get_scheduler
import torch.nn.functional as F
import torch.utils.data as data

"""Restituisce l'identificativo numerico associato al token <pad> nel tokenizer, se qusto non è presente restituisce 0"""
def get_pad_id_from_tokenizer(tokenizer):
    pad_id = tokenizer.token_to_id("<pad>")
    return pad_id if pad_id is not None else 0

"""
Implementa la funzione di costo Cross-Entropy per modelli sequence-to-sequence.
Ignora i token di pagging per evitare di influenzare la stima delle perdite
"""
class CrossEntropySeq2Seq(torch.nn.Module):
    def __init__(self, ignore_index: int):
        super().__init__()
        self.loss_fct = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits, labels):
        B, T, V = logits.size()
        return self.loss_fct(
            logits.contiguous().view(B * T, V),
            labels.contiguous().view(B * T)
        )

"""Calcola la perdita media su set di validazione. Monitora le prestazioni del modello per ogni epoca"""
@torch.no_grad()
def get_val_loss(model, val_loader, loss_fn, device, pad_id):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in val_loader:
        src = batch["input_ids"].to(device)
        tgt = batch["target_ids"].to(device)
        tgt_inp, labels = tgt[:, :-1], tgt[:, 1:]
        logits = model(src, tgt_inp, src_mask=None, tgt_mask=None)
        loss = loss_fn(logits, labels)
        not_pad = (labels != pad_id).sum().item()
        total_loss += loss.item() * not_pad
        total_tokens += not_pad
    return total_loss / max(1, total_tokens)


"""Inizializza il modello in base al tipo di architettura selezionata:
    - standard : modello Transformer con attention classica
    - mla-rope : modello ibrido con multi-latent attention e RoPE
"""
def build_model(cfg: ModelConfig):
    if cfg.attention_type == "standard":
        return T5Standard(cfg)
    elif cfg.attention_type == "mla_rope":
        return T5_MLA_RoPE(cfg)
    else:
        raise ValueError(f"Attention type non riconosciuto: {cfg.attention_type}")

"""Esegue l' addestramento completo di un modello con i parametri specficati nel cfg adibito"""
def train_single_model(cfg: ModelConfig, verbose=False):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    tok = Tokenizer.from_file(path.tokenizer_json)
    train_loader, val_loader, _ = get_dataloaders(cfg, show_info=False)

    """Questa è una funzione di padding per uniformare le squenze"""

    def pad_collate_fn(batch):
        input_ids = [torch.tensor(b["input_ids"]) for b in batch]
        target_ids = [torch.tensor(b["target_ids"]) for b in batch]
        pad_id = get_pad_id_from_tokenizer(tok)
        max_inp = max(x.size(0) for x in input_ids)
        max_tgt = max(x.size(0) for x in target_ids)
        input_ids = [F.pad(x, (0, max_inp - x.size(0)), value=pad_id) for x in input_ids]
        target_ids = [F.pad(x, (0, max_tgt - x.size(0)), value=pad_id) for x in target_ids]
        return {"input_ids": torch.stack(input_ids), "target_ids": torch.stack(target_ids)}

    "Per il tuning uso solo il 50% del dataset"
    train_subset = int(0.5 * len(train_loader.dataset))
    val_subset = int(0.5 * len(val_loader.dataset))

    if train_subset > 0 and val_subset > 0:
        train_loader = data.DataLoader(
            data.Subset(train_loader.dataset, range(train_subset)),
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=pad_collate_fn
        )
        val_loader = data.DataLoader(
            data.Subset(val_loader.dataset, range(val_subset)),
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=pad_collate_fn
        )

    model = build_model(cfg).to(device)
    optimizer = get_optimizer(model, cfg)
    total_steps = len(train_loader) * cfg.num_epochs
    scheduler = get_scheduler(optimizer, cfg, total_steps)

    pad_id = get_pad_id_from_tokenizer(tok)
    loss_fn = CrossEntropySeq2Seq(ignore_index=pad_id)
    best_val_loss = float("inf")

    """Ciclo di training"""
    for epoch in range(cfg.num_epochs):
        model.train()
        running_loss, total_tokens = 0.0, 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.num_epochs}", leave=False)

        for batch in loop:
            src = batch["input_ids"].to(device)
            tgt = batch["target_ids"].to(device)
            tgt_inp, labels = tgt[:, :-1], tgt[:, 1:]

            logits = model(src, tgt_inp, src_mask=None, tgt_mask=None)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()

            not_pad = (labels != pad_id).sum().item()
            running_loss += loss.item() * not_pad
            total_tokens += not_pad
            loop.set_postfix(loss=loss.item())

        val_loss = get_val_loss(model, val_loader, loss_fn, device, pad_id)
        best_val_loss = min(best_val_loss, val_loss)

        if verbose:
            print(f"[Epoch {epoch+1}] Val Loss = {val_loss:.4f}")

    return best_val_loss

"""Questa è una funzione obiettivo per Optuna. Ogni trial prova una diversa configurazione di iperparametri 
e restituisce la perdita associata"""
def objective(trial, attention_type):

    cfg = ModelConfig(
        attention_type=attention_type,
        d_model=256,
        n_heads=4,
        n_enc=2,
        n_dec=2,
        d_ff=1024,
        max_len=256,
        dropout=trial.suggest_float("dropout", 0.05, 0.25),
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 5e-4, log=True),
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 5e-3, log=True),
        mask_prob=trial.suggest_float("mask_prob", 0.1, 0.3),
        max_span=trial.suggest_int("max_span", 2, 6),
        batch_size= 16,
        scheduler_warmup_steps=trial.suggest_int("scheduler_warmup_steps", 100, 500),
        num_epochs=20
    )

    val_loss = train_single_model(cfg, verbose=False)
    return val_loss

if __name__ == "__main__":
    print("NanoSocrates Hyperparameter Tuning")
    print("Scegli il tipo di attenzione da testare:")
    print("1. standard")
    print("2. mla_rope")
    choice = input("\nInserisci il numero corrispondente: ").strip()
    attention_map = {"1": "standard", "2": "mla_rope"}
    attention_type = attention_map.get(choice)
    try:
        n_trials = int(input("\nInserisci il numero di trial (es. 5 o 10): ").strip())
    except ValueError:
        n_trials = 5
    study_name = f"NanoSocrates_{attention_type.upper()}_Tuning"
    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(lambda trial: objective(trial, attention_type), n_trials=n_trials, timeout=None)
    print("\nBest Trial:")
    print("  Validation Loss:", study.best_trial.value)
    print("  Params:", json.dumps(study.best_trial.params, indent=2))
    avg_loss = sum(t.value for t in study.trials if t.value is not None) / len(study.trials)
    print(f"Val Loss media: {avg_loss:.4f}")
    os.makedirs(path.tuning_optuna, exist_ok=True)
    save_path = os.path.join(path.tuning_optuna, f"optuna_best_{attention_type}.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(study.best_trial.params, f, indent=2)
    print(f"\nParametri migliori salvati in: {save_path}")

