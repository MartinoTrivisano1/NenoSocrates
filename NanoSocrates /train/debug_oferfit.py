"""
Questo script esegue un test di overfitting controllato su un singolo esempio estratto casualmente dal dataset
formattato. L'obiettivo è verificare il corretto comportamento del modello.
Questo è uno script non implementato nella pipeline , utilizzato esclusivamente per verifica.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tokenizers import Tokenizer
from config import ModelConfig
from models.model_t5_standard import T5Standard
from models.model_t5_mla_rope import T5_MLA_RoPE
import path, json, random

cfg = ModelConfig()
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
torch.manual_seed(cfg.seed)
print(f"Device: {DEVICE}")

tokenizer = Tokenizer.from_file(path.tokenizer_json)

"""Qui inserisci il modello che si vuole verificare"""
model = T5Standard(cfg).to(DEVICE)
#model = T5_MLA_RoPE(cfg).to(DEVICE)

optimizer = optim.AdamW(model.parameters(), lr=cfg.learning_rate)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.token_to_id("<pad>"))

with open(path.formatted_tasks_json, "r", encoding="utf-8") as f:
    dataset = json.load(f)

sample = random.choice(dataset)

"""L'esempio che viene scelto casualmente prende in considerazione soli 150 caratteri per "
 evitare che il log diventi troppo lungo"""

print("\nEsempio scelto per overfit:")
print(f"Input : {sample['input'][:150]}")
print(f"Target: {sample['target'][:150]}\n")


"""Converte coppie input/target in tensori di ID con padding fino a max_len."""
def encode_text_pair(input_text, target_text, tokenizer, max_len):
    src = tokenizer.encode(input_text).ids[:max_len]
    tgt = tokenizer.encode(target_text).ids[:max_len]
    pad_id = tokenizer.token_to_id("<pad>")
    src += [pad_id] * (max_len - len(src))
    tgt += [pad_id] * (max_len - len(tgt))
    return torch.tensor([src], device=DEVICE), torch.tensor([tgt], device=DEVICE)

src, tgt = encode_text_pair(sample["input"], sample["target"], tokenizer, cfg.max_len)
"""Costruzione delle maschere: maschera sorgente e maschera target"""
pad_id = tokenizer.token_to_id("<pad>")
src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
tgt_mask = torch.tril(torch.ones((1, 1, cfg.max_len-1, cfg.max_len-1), device=DEVICE)).bool()


model.train()
print("Inizio overfit su 1 esempio\n")

"Loop Training per un solo esempio"
for step in range(151):
    optimizer.zero_grad()
    logits = model(src, tgt[:, :-1], src_mask=src_mask, tgt_mask=tgt_mask)
    loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt[:, 1:].reshape(-1))
    loss.backward()
    optimizer.step()
    if step % 25 == 0 or step == 300:
        print(f"Step {step:03d} | Loss = {loss.item():.4f}")
print("\nOverfit test completed.")