"""
Questo script addestra un Tokenizer Byte-Pair encoding.
Esso utilizza un corpus generato dai task che sono stati formati nello sctipt "task_formatting.py".
L'obitettivo dello script è costruire un vocabolario compatto che includa sia i token linguistici e sia quelli
strutturali specifici per le tripe RDF.
"""
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
import os
import json
from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing
import path
from config import ModelConfig

cfg = ModelConfig()
dataset_path = path.formatted_tasks_json
os.makedirs(path.tokenizer, exist_ok=True)
SPECIAL_TOKENS = [
    "<SOT>", "<EOT>", "<SUBJ>", "<PRED>", "<OBJ>",
    "<RDF2Text>", "<Text2RDF>", "<CONTINUERDF>", "<MASK>",
    "<pad>", "<unk>", "<bos>", "<eos>"
]

with open(dataset_path, "r", encoding="utf-8") as f:
    data = json.load(f)

"""Questo code crea il corpus concatenando gli input e i target."""
corpus_file = os.path.join(path.tokenizer, "bpe_corpus.txt")
with open(corpus_file, "w", encoding="utf-8") as out:
    for entry in data:
        out.write(entry["input"].strip() + "\n")
        out.write(entry["target"].strip() + "\n")
print(f"Corpus generato: {corpus_file}")

"""Iinizializza un tokenizer BPE per poi avviare l'addestramento"""
tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = ByteLevel()
trainer = BpeTrainer(
    vocab_size=cfg.vocab_size,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS
)
tokenizer.train(files=[corpus_file], trainer=trainer)

"""Questa è la fase di post-processing che inserisce i <bos> e <eos> durante la tokenizzazione"""
tokenizer.post_processor = TemplateProcessing(
    single=f"<bos> $A <eos>",
    pair=f"<bos> $A <eos> $B:1 <eos>:1",
    special_tokens=[
        ("<bos>", tokenizer.token_to_id("<bos>")),
        ("<eos>", tokenizer.token_to_id("<eos>")),
    ],
)
save_path = os.path.join(path.tokenizer, "tokenizer.json")
tokenizer.save(save_path)
print(f"Tokenizer salvato in: {save_path}")
print(f"Vocabolario totale: {tokenizer.get_vocab_size()}")