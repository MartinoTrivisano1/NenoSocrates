"""
Modulo che gestisce l'intero process di training, validation e test dei modelli T5.
Include: gestione degli scheduler, optimizer e early stopping, logging continuo con tqdm
supporto multitask e valutazione su test set.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
from torch.nn.utils import clip_grad_norm_
import os
from typing import Dict, Any
from train.datamodule import get_dataloaders
from train.optimizer import get_optimizer
from train.scheduler import get_scheduler
from train.utils_train import set_seed
from models.model_t5_standard import T5Standard
from models.model_t5_mla_rope import T5_MLA_RoPE
from config import ModelConfig
import path


cfg = ModelConfig()

def make_subsequent_mask(sz: int, device: torch.device):
    mask = torch.tril(torch.ones((sz, sz), device=device, dtype=torch.bool))
    return mask.unsqueeze(0).unsqueeze(0)


def get_pad_id_from_tokenizer(tokenizer) -> int:
    pad_id = tokenizer.token_to_id("<pad>")
    return pad_id if pad_id is not None else 0


class CrossEntropySeq2Seq(nn.Module):
    def __init__(self, ignore_index: int, label_smoothing=cfg.label_smoothing):
        super().__init__()
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.label_smoothing = label_smoothing

    def forward(self, logits, labels):
        B, T, V = logits.size()
        B2, T2 = labels.size()
        min_len = min(T, T2)
        logits = logits[:, :min_len, :]
        labels = labels[:, :min_len]

        return self.loss_fct(
            logits.contiguous().view(B * min_len, V),
            labels.contiguous().view(B * min_len)
        )


def build_model(cfg: ModelConfig):
    if cfg.attention_type == "standard":
        return T5Standard(cfg)
    elif cfg.attention_type == "mla_rope":
        return T5_MLA_RoPE(cfg)
    else:
        raise ValueError(f"attention_type non riconosciuto: {cfg.attention_type}")

"Funzione per la gestione della singola epoca con possibilità di poter vedere l'andamento per ogni batch per singolo task"
def train_one_epoch(model, dataloader, optimizer, scheduler, loss_fn,
                    device, pad_id: int, grad_clip=cfg.grad_clip,
                    tokenizer=None, log_interval=50) -> Dict[str, Any]:

    model.train()
    running_loss, total_tokens = 0.0, 0
    task_loss_accum = {}

    for batch_idx, batch in enumerate(dataloader):
        src = batch["input_ids"].to(device)
        tgt = batch["target_ids"].to(device)
        tasks = batch.get("tasks", ["Unknown"] * src.size(0))
        main_task = tasks[0]

        optimizer.zero_grad(set_to_none=True)

        if main_task in ("Text2RDF", "RDF2Text"):
            tgt_inp, labels = tgt[:, :-1], tgt[:, 1:]
            src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
            pad_mask = (tgt_inp != pad_id).unsqueeze(1).unsqueeze(2)
            tgt_mask = (make_subsequent_mask(tgt_inp.size(1), device) & pad_mask).to(device)
            logits = model(src, tgt_inp, src_mask=src_mask, tgt_mask=tgt_mask)

        elif main_task == "MASK":
            src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
            logits = model(src, None, src_mask=src_mask, tgt_mask=None)
            labels = tgt

        elif main_task == "CONTINUERDF":
            tgt_inp, labels = tgt[:, :-1], tgt[:, 1:]
            tgt_mask = make_subsequent_mask(tgt_inp.size(1), device)
            logits = model(None, tgt_inp, src_mask=None, tgt_mask=tgt_mask)

        else:
            raise ValueError(f"Task sconosciuto: {main_task}")

        min_len = min(logits.size(1), labels.size(1))
        logits = logits[:, :min_len, :]
        labels = labels[:, :min_len]

        loss = loss_fn(logits, labels)

        loss.backward()
        clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler:
            scheduler.step()

        not_pad = (labels != pad_id).sum().item()
        running_loss += loss.item() * not_pad
        total_tokens += not_pad
        task_loss_accum[main_task] = task_loss_accum.get(main_task, 0.0) + loss.item()

        if batch_idx % log_interval == 0:
            color = {
                "MASK": "\033[95m",
                "Text2RDF": "\033[94m",
                "RDF2Text": "\033[92m",
                "CONTINUERDF": "\033[93m",
            }.get(main_task, "\033[90m")
            reset = "\033[0m"
            print(f"{color}[BATCH {batch_idx:04d}] Task: {main_task:<12} | Loss: {loss.item():.4f}{reset}")

    mean_loss = running_loss / max(1, total_tokens)
    task_mean = {t: round(v / len(dataloader), 4) for t, v in task_loss_accum.items()}
    return {"loss": mean_loss, "task_loss": task_mean}


@torch.no_grad()
def evaluate(model, dataloader, loss_fn, device, pad_id: int) -> Dict[str, Any]:
    model.eval()
    running_loss, total_tokens = 0.0, 0
    task_loss_accum = {}

    print("\nInizio valutazione")
    for batch_idx, batch in enumerate(dataloader):
        src = batch["input_ids"].to(device)
        tgt = batch["target_ids"].to(device)
        tasks = batch.get("tasks", ["Unknown"] * src.size(0))
        main_task = tasks[0]

        if main_task in ("Text2RDF", "RDF2Text"):
            tgt_inp, labels = tgt[:, :-1], tgt[:, 1:]
            src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
            pad_mask = (tgt_inp != pad_id).unsqueeze(1).unsqueeze(2)
            tgt_mask = (make_subsequent_mask(tgt_inp.size(1), device) & pad_mask).to(device)
            logits = model(src, tgt_inp, src_mask=src_mask, tgt_mask=tgt_mask)

        elif main_task == "MASK":
            src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
            logits = model(src, None, src_mask=src_mask, tgt_mask=None)
            labels = tgt

        elif main_task == "CONTINUERDF":
            tgt_inp, labels = tgt[:, :-1], tgt[:, 1:]
            tgt_mask = make_subsequent_mask(tgt_inp.size(1), device)
            logits = model(None, tgt_inp, src_mask=None, tgt_mask=tgt_mask)

        else:
            continue

        min_len = min(logits.size(1), labels.size(1))
        logits = logits[:, :min_len, :]
        labels = labels[:, :min_len]

        loss = loss_fn(logits, labels)
        not_pad = (labels != pad_id).sum().item()

        running_loss += loss.item() * not_pad
        total_tokens += not_pad
        task_loss_accum[main_task] = task_loss_accum.get(main_task, 0.0) + loss.item()

        if batch_idx % 50 == 0:
            print(f"Val batch {batch_idx:03d} | Task: {main_task:<12} | Loss: {loss.item():.4f}")

    mean_loss = running_loss / max(1, total_tokens)
    task_mean = {t: round(v / len(dataloader), 4) for t, v in task_loss_accum.items()}

    print("Fine valutazione.\n")
    return {"val_loss": mean_loss, "val_task_loss": task_mean}


"Funzione di training completo"
def fit(cfg: ModelConfig, tokenizer):
    set_seed(cfg.seed)

    checkpoints_dir = path.result_chechkpoints
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(path.result_logs, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")

    train_loader, val_loader, test_loader = get_dataloaders(cfg, show_info=False)
    model = build_model(cfg).to(device)
    optimizer = get_optimizer(model, cfg)
    total_steps = max(1, len(train_loader)) * cfg.num_epochs
    scheduler = get_scheduler(optimizer, cfg, total_steps)

    pad_id = get_pad_id_from_tokenizer(tokenizer)
    loss_fn = CrossEntropySeq2Seq(ignore_index=pad_id, label_smoothing=cfg.label_smoothing)

    best_val = float("inf")
    history = []
    epochs_no_improve = 0
    patience = cfg.early_stopping_patience

    total_batches = len(train_loader) * cfg.num_epochs
    pbar = tqdm(total=total_batches, desc="Training Progress", ncols=100, dynamic_ncols=True, leave=True, position=0)

    try:
        for epoch in range(1, cfg.num_epochs + 1):
            train_log = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, pad_id)
            val_log = evaluate(model, val_loader, loss_fn, device, pad_id)

            log = {"epoch": epoch, **train_log, **val_log}
            history.append(log)

            pbar.update(len(train_loader))
            pbar.set_postfix_str(f"Epoch {epoch}/{cfg.num_epochs} | Train Loss: {train_log['loss']:.4f} | Val Loss: {val_log['val_loss']:.4f}")

            "Gestione dell'Early stopping"
            if val_log["val_loss"] < best_val:
                best_val = val_log["val_loss"]
                epochs_no_improve = 0
                ckpt_path = os.path.join(checkpoints_dir, f"best_{cfg.attention_type}_model.pt")
                torch.save({
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch
                }, ckpt_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    pbar.write(f"\nEarly Stopping — nessun miglioramento dopo {patience} epoche.")
                    break

    except KeyboardInterrupt:
        print("\nInterruzione manuale — salvo checkpoint corrente.")
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch
        }, os.path.join(checkpoints_dir, f"interrupted_{cfg.attention_type}_model.pt"))
        print("Checkpoint intermedio salvato.")

    pbar.close()

    best_ckpt = os.path.join(checkpoints_dir, f"best_{cfg.attention_type}_model.pt")
    if os.path.exists(best_ckpt):
        checkpoint = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)

    test_log = evaluate(model, test_loader, loss_fn, device, pad_id)
    print(f"\nTest Loss: {test_log['val_loss']:.4f}")
    print(f"Loss per task nel test set: {test_log['val_task_loss']}")

    final_train_loss = history[-1]["loss"]
    final_val_loss = history[-1]["val_loss"]
    print(f"\nLoss finale — Train: {final_train_loss:.4f} | Val: {final_val_loss:.4f}")

    return history



