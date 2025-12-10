"""
Questo script converte il dataset RDF - text in una collazione di esempi per il training multitask, ogni esempio è
caratteroizzato da una coppia (input, target) etichettati tramite token speciali che identificano il tipo di task da
apprendere.
I task sono:
1. Text2RDF che spcifica il passaggio dal text naturale a triple RDF corrispondenti
2. RDF2text che specifica il passaggio dalle triple RDF a un text natuale
3. RDFCompletation 1 (MASK) che è inerente al completamento di triple che vengono parzialmente masckerate
4. RDFCompletation 2 (CONTINUEDRDF) che è inerente al completamento di sequenze RDF concatenate
Il risultato finale di questo script è il file formatted_tasks.json , da cui verra costruito il corpus del tokenizer.
"""
import json
import random
from collections import Counter
import path
import re
from config import ModelConfig

print("Avvio script task_formatting.py")

cfg = ModelConfig()
MASK_TOKEN = "<MASK>"
SOT_TOKEN = "<SOT>"
EOT_TOKEN = "<EOT>"
SUBJ_TOKEN = "<SUBJ>"
PRED_TOKEN = "<PRED>"
OBJ_TOKEN = "<OBJ>"

with open(path.final_dataset_json, "r", encoding="utf-8") as f:
    data = json.load(f)

formatted = []

for entry in data:
    text = entry["text"].strip()
    triples = entry["triples"].strip()
    triple_list = [t.strip() for t in triples.split("<SOT>") if t.strip()]
    triple_list = ["<SOT>" + t for t in triple_list]

    "TASK 1 - Text2RDF"
    formatted.append({
        "task": "Text2RDF",
        "input": f"{text} <Text2RDF>",
        "target": triples
    })

    "TASK 2 - RDF2Text"
    prompt_full = (
        f"Generate a natural language description for the following RDF triples about a film: "
        f"{triples} <RDF2Text>"
    )
    formatted.append({
        "task": "RDF2Text",
        "input": prompt_full,
        "target": text
    })

    if len(triple_list) > 5:
        sampled_triples = " ".join(random.sample(triple_list, k=min(5, len(triple_list))))
        prompt_short = (
            f"Summarize briefly the main information from these RDF triples: "
            f"{sampled_triples} <RDF2Text>"
        )
        formatted.append({
            "task": "RDF2Text",
            "input": prompt_short,
            "target": text
        })

    "Task 3 — MASK"
    for triple in triple_list:
        if random.random() < cfg.mask_prob:
            base = triple.strip()
            mask_type = random.choice(["subj", "pred", "obj"])

            if mask_type == "subj":
                pattern = r"(<SUBJ>)(.*?)(<PRED>)"
            elif mask_type == "pred":
                pattern = r"(<PRED>)(.*?)(<OBJ>)"
            else:
                pattern = r"(<OBJ>)(.*?)(<EOT>)"

            match = re.search(pattern, base)
            if not match:
                continue

            original_segment = match.group(2).strip()
            tokens = original_segment.split("_")
            n_tokens = len(tokens)
            if n_tokens == 0:
                continue

            span_len = random.randint(1, min(cfg.max_span, n_tokens))
            start_idx = random.randint(0, max(0, n_tokens - span_len))

            masked_span = "_".join(tokens[start_idx:start_idx + span_len])
            masked_value = masked_span.strip()

            masked_segment = original_segment.replace(masked_value, "<MASK>", 1)
            masked_text = base.replace(original_segment, masked_segment, 1)

            formatted.append({
                "task": "MASK",
                "input": masked_text,
                "target": masked_value
            })

    "Task 4 — CONTINUERDF"
    if len(triple_list) > 1:
        first = triple_list[0]
        continuation = " ".join(triple_list[1:])
        formatted.append({
            "task": "CONTINUERDF",
            "input": f"{first} <CONTINUERDF>",
            "target": continuation
        })



task_counts = Counter([ex["task"] for ex in formatted])
min_count = min(task_counts.values())

balanced = []
for task in task_counts.keys():
    examples = [ex for ex in formatted if ex["task"] == task]
    if len(examples) > min_count:
        examples = random.sample(examples, min_count)
    balanced.extend(examples)

with open(path.formatted_tasks_json, "w", encoding="utf-8") as f:
    json.dump(balanced, f, indent=2, ensure_ascii=False)

task_counts = Counter([ex["task"] for ex in balanced])
total = len(balanced)
print(f"\nCreati {total} esempi totali in {path.formatted_tasks_json}")
print("Distribuzione per task:")
for task, count in task_counts.items():
    perc = (count / total) * 100
    print(f"   - {task}: {count} ({perc:.1f}%)")

print("\nEsempio casuale:")
sample = random.choice(balanced)
print(json.dumps(sample, indent=2, ensure_ascii=False))