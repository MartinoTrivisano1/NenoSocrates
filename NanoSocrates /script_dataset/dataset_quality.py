"""
Questo è uno script singolo che permette di verificare la qualità del dataset che è stato definito nei due script
prededenti (get_movies e final_dataset). Conferendo una percentuale di qualità.
In particolar modo permette di valutare la coerenza semantica tra le triple RDF e gli abstract testuali associati ai film.
Questo è un file non implementato all'interno della pipeline del main.
"""
import json
import re
import path
"""
Funzione che permette di normalizzare il testo ,impostando : tutto minuscolo, rimozione di caratteri speciali e spazi multipli
"""
def normalize_text(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
"""
Funzione che verifica se un'entità RDF è coerente con l'abstract del film , una tripla è considerata 
coerente se almeno il 60% dei token dell'entità è presente nel testo.
"""
def is_soft_match(entity: str, text_tokens: set, threshold: float = 0.6) -> bool:
    ent_tokens = set(normalize_text(entity).split())
    if not ent_tokens:
        return False
    overlap = len(ent_tokens & text_tokens)
    return (overlap / len(ent_tokens)) >= threshold
"""
Funzione che esegue il controllo di qualità del dataset
"""
def check_dataset_quality(dataset_path):
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print("Avvio controllo qualità del dataset")
    total_films = len(dataset)
    good_films = 0
    total_triples = 0
    total_matched = 0
    for film in dataset:
        film_name = film.get("film", "???")
        abstract = film.get("abstract", "")
        triples = film.get("rdf_triples", [])
        text_tokens = set(normalize_text(abstract).split())
        matched = 0
        for triple in triples:
            m = re.findall(r"<OBJ>(.*?)<EOT>", triple)
            if not m:
                continue
            obj = m[0].replace("dbr:", "").replace("dbo:", "").replace("dbp:", "")
            obj = obj.strip('"')
            if is_soft_match(obj, text_tokens):
                matched += 1
        total_triples += len(triples)
        total_matched += matched
        match_ratio = (matched / len(triples)) if triples else 0.0
        if match_ratio > 0:
            good_films += 1
        print(f"{film_name:<40} → {matched}/{len(triples)} triple matchate ({match_ratio*100:.1f}%)")
    avg_match = (total_matched / total_triples) * 100 if total_triples > 0 else 0

    """Qui cerca di eliminare tutti i film che sono caratterizzati da una oercentuale del controllo pari a 0 del  final_dataset"""
    print("\nReport Qualità Dataset:")
    print(f"Totale film analizzati: {total_films}")
    print(f"Film con almeno 1 tripla coerente: {good_films}/{total_films} ({good_films/total_films*100:.1f}%)")
    print(f"Media matching globale: {avg_match:.1f}%")

if __name__ == "__main__":
    dataset_path = path.mini_dataset_json
    check_dataset_quality(dataset_path)