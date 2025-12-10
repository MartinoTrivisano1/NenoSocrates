"""
Modulo che gestisce il caricamento, la tokenizzazione e la suuddivisione del dataset formattato per il training,
la validazione e il test.
"""
from collections import defaultdict, Counter
import random
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer
import torch
import json
import path
from config import ModelConfig


cfg = ModelConfig()
random.seed(cfg.seed)

"""Dataset personalizzato per i task del framework NanoSocrates"""
class NanosocratesDataset(Dataset):
    def __init__(self, tokenizer_path, dataset_path, max_len=cfg.max_len):
        super().__init__()
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        with open(dataset_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]
        src = example["input"]
        tgt = example["target"]
        task = example.get("task", "Unknown")

        enc_inp = self.tokenizer.encode(src)
        enc_tgt = self.tokenizer.encode(tgt)

        input_ids = enc_inp.ids[:self.max_len]
        target_ids = enc_tgt.ids[:self.max_len]

        input_mask = [1] * len(input_ids)
        target_mask = [1] * len(target_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "input_mask": torch.tensor(input_mask, dtype=torch.long),
            "target_mask": torch.tensor(target_mask, dtype=torch.long),
            "task": task,
            "raw_input": src,
            "raw_output": tgt,
        }



def collate_fn(batch):
    tokenizer = Tokenizer.from_file(path.tokenizer_json)
    pad_id = tokenizer.token_to_id("<pad>")

    max_len = max(
        max(len(x["input_ids"]) for x in batch),
        max(len(x["target_ids"]) for x in batch)
    )

    def pad(seq):
        pad_len = max_len - len(seq)
        if pad_len > 0:
            seq = torch.cat([seq, torch.full((pad_len,), pad_id, dtype=torch.long)])
        return seq

    input_ids = torch.stack([pad(x["input_ids"]) for x in batch])
    target_ids = torch.stack([pad(x["target_ids"]) for x in batch])
    input_mask = torch.stack([pad(x["input_mask"]) for x in batch])
    target_mask = torch.stack([pad(x["target_mask"]) for x in batch])
    tasks = [x["task"] for x in batch]

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "input_mask": input_mask,
        "target_mask": target_mask,
        "tasks": tasks
    }


"""Funzione che mi permette di crare i batch per poi generare i dataset di train(80%), val (10%) e test(10%)."
 Viene effettuato un bilancimanto dei dati cercando di fornire gli esempi piu o meno paritari ai dataset."""
def get_dataloaders(cfg: ModelConfig, show_info: bool = True):
    dataset_path = path.formatted_tasks_json

    with open(dataset_path, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    grouped = defaultdict(list)
    for ex in all_data:
        grouped[ex["task"]].append(ex)

    min_count = min(len(v) for v in grouped.values())
    balanced = []
    for task, examples in grouped.items():
        balanced.extend(random.sample(examples, min_count))
    random.shuffle(balanced)

    total_size = len(balanced)
    test_size = int(0.1 * total_size)
    val_size = int(0.1 * total_size)
    train_size = total_size - val_size - test_size

    train_data = balanced[:train_size]
    val_data = balanced[train_size:train_size + val_size]
    test_data = balanced[train_size + val_size:]


    train_ds = NanosocratesDataset(path.tokenizer_json, dataset_path, cfg.max_len)
    val_ds = NanosocratesDataset(path.tokenizer_json, dataset_path, cfg.max_len)
    test_ds = NanosocratesDataset(path.tokenizer_json, dataset_path, cfg.max_len)

    train_ds.data = train_data
    val_ds.data = val_data
    test_ds.data = test_data


    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)
    test_dl = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)

    if show_info:
        counts = Counter([ex["task"] for ex in balanced])
        print("\nDataset bilanciato per task:")
        for t, c in counts.items():
            print(f"   - {t}: {c} ({c/len(balanced)*100:.1f}%)")

        print(f"\nSplit completato:")
        print(f"   - Train: {len(train_ds)}")
        print(f"   - Val:   {len(val_ds)}")
        print(f"   - Test:  {len(test_ds)}")

    return train_dl, val_dl, test_dl