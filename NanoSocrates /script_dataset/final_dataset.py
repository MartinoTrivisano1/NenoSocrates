"""
Questo script specifica una gestione dal dataset, prende in input il file json in output dallo script
"get_movies.py".
Preso in input il dataset grezzo  viene effettuato un filtraggio delle voci incomplete o poco informative (abstract
troppo brevi o con poche triple)
Effettua una modellazione delle triple inserendole in un unica stringa concatenata per ciascun esempio
Effettua una rimozione dei duplicati ed effettua uno shuffle.
Infine viene salvato in un nuovo file JSON
"""
import json
import random
import path
import re

print("Costruzione dataset finale  con coppie abstract/triple")
with open(path.mini_dataset_json, "r", encoding="utf-8") as f:
    data = json.load(f)

final_data = []

def clean_text(t: str) -> str:
    t = t.replace('\\"', '"').replace("\\'", "'")
    t = t.replace("\\n", " ").replace("\\t", " ")
    t = re.sub(r'\s+', ' ', t.strip())
    return t

for entry in data:
    abstract = clean_text(entry.get("abstract", ""))
    triples = entry.get("rdf_triples", [])
    if not abstract or not triples:
        continue

    triples_joined = " ".join(t.strip() for t in triples if t.strip())
    """Filtro per la coerenza"""
    if len(abstract.split()) < 10 or len(triples) < 2:
        continue

    """Taglia oltre le 200 parole"""
    words = abstract.split()
    if len(words) > 200:
        abstract = " ".join(words[:200]) + "..."

    final_data.append({
        "text": abstract,
        "triples": triples_joined
    })

seen = set()
unique_data = []
for ex in final_data:
    pair = (ex["text"], ex["triples"])
    if pair not in seen:
        seen.add(pair)
        unique_data.append(ex)
random.shuffle(unique_data)

print(f"Final dataset contains {len(unique_data)} examples")
with open(path.final_dataset_json, "w", encoding="utf-8") as f:
    json.dump(unique_data, f, indent=2, ensure_ascii=False)
print(f"Saved to {path.final_dataset_json}")