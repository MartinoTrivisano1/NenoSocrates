"""
Questo script "get_movies.py" costruisce il primo modulo della pipeline del progetto.
Il suo scopo è estrarre automaticamente da DBpedia un insieme di film con le rispettive descrizioni testuali (abstract)
e le relative triple RDF che rappresentano informazioni strutturate.
Il risultato finale viene salvato in un formato JSON
"""
import json
import time
import ssl
import re
import sys
from SPARQLWrapper import SPARQLWrapper, JSON
import path
import random

print("Avvio script get_movies.py")
"""
Questo mi permette di prendere il limite di movies che vengono posti in input nel main (di default è 1000)
"""
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
print(f"Numero massimo di film da scaricare: {limit}")
batch_size = limit if limit <= 100 else 100

ssl._create_default_https_context = ssl._create_unverified_context
sparql = SPARQLWrapper("https://dbpedia.org/sparql")
sparql.setReturnFormat(JSON)
sparql.setTimeout(60)

PREFIXES = {
    "http://dbpedia.org/resource/": "dbr:",
    "http://dbpedia.org/ontology/": "dbo:",
    "http://dbpedia.org/property/": "dbp:",
    "http://dbpedia.org/class/yago/": "yago:",
    "http://www.w3.org/2000/01/rdf-schema#": "rdfs:",
    "http://purl.org/dc/terms/": "dct:",
    "http://xmlns.com/foaf/0.1/": "foaf:",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "rdf:",
    "http://www.w3.org/2002/07/owl#": "owl:",
    "http://schema.org/": "schema:",
    "http://www.wikidata.org/entity/": "wd:",
    "http://www.w3.org/2001/XMLSchema#": "xsd:",
    "http://www.w3.org/2004/02/skos/core#": "skos:",
    "http://purl.org/dc/elements/1.1/": "dc:",
    "http://www.geonames.org/ontology#": "gn:",
    "http://www.w3.org/2006/vcard/ns#": "vcard:",
    "http://www.w3.org/ns/prov#": "prov:",
}

"""
Questa funzione permette di poter associare ogni elemento preso delle triple per poterle ridurre
"""
def shorten(uri: str) -> str:
    for base, prefix in PREFIXES.items():
        if uri.startswith(base):
            return uri.replace(base, prefix)
    return uri

"""Pulisce i literal rimuovendo caratteri strani e doppi backslash."""
def clean_literal(text: str) -> str:

    text = text.replace('\\"', '"').replace("\\'", "'")
    text = re.sub(r'\s+', ' ', text.strip())
    text = re.sub(r'[^a-zA-Z0-9\s.,:;!?\'"()-]', '', text)
    return text
"""
Questa è la funzione che fornito in input l'URI del file e il relativo abstract , permette di poter interrogare l'endpoint
permettendo di estrarre le triple RDF pertinenti.
"""
def get_triples(uri, abstract):
    keywords = set(re.findall(r"\b\w+\b", abstract.lower()))
    query = f"""
    SELECT ?p ?o WHERE {{
        <{uri}> ?p ?o .
        FILTER(
            ?p NOT IN (
                rdf:type, dbo:wikiPageID, dbo:wikiPageRevisionID, dbo:wikiPageLength,
                dbo:wikiPageOutDegree, dbo:wikiPageInDegree, foaf:depiction, owl:sameAs,
                dbo:wikiPageExternalLink, dbo:abstract, dbo:thumbnail
            )
            && (!isLiteral(?o) || lang(?o) = '' || lang(?o) = 'en')
        )
    }} LIMIT 2000
    """
    sparql.setQuery(query)
    try:
        res = sparql.query().convert()
    except Exception as e:
        print(f"Errore query per {uri}: {e}")
        return []

    triples_set = set()
    for r in res["results"]["bindings"]:
        p, o = shorten(r["p"]["value"]), r["o"]["value"]

        p_keyword = p.split(":")[-1].replace("_", " ").lower()
        o_text = o.lower() if not o.startswith("http") else ""
        if not (p_keyword in abstract.lower() or any(kw in o_text for kw in keywords)):
            continue
        triple = f"<SOT><SUBJ>{shorten(uri)}<PRED>{p}<OBJ>"
        if o.startswith("http"):
            triple += f"{shorten(o)}<EOT>"
        else:
            triple += f"\"{clean_literal(o)}\"<EOT>"
        triples_set.add(triple)

    return list(triples_set)

dataset = []
start_time = time.time()

"""
Questa query permette di poter limitare il quantitavo di richieste , dividendo la richeista di fil totali in batch cosi
da non sovraccaricare l'endpoint e quindi non crashre
"""
for offset in range(0, limit, batch_size):
    q = f"""
    SELECT ?film ?abstract WHERE {{
        ?film a dbo:Film .
        ?film dbo:abstract ?abstract .
        FILTER(lang(?abstract) = 'en')
    }} LIMIT {batch_size} OFFSET {offset}
    """
    sparql.setQuery(q)

    try:
        results = sparql.query().convert()
    except Exception as e:
        print(f"Query batch fallita a offset {offset}: {e}")
        continue

    for r in results["results"]["bindings"]:
        film_uri = r["film"]["value"]
        abstract = r["abstract"]["value"]
        triples = get_triples(film_uri, abstract)
        """
        Verifica che il film abbia almeno due triple RDF rilevanti , permettendo di avere degli esempi del dataset che 
        contengano un informazione strutturata.
        """
        if len(triples) >= 2:
            dataset.append({
                "film": film_uri.split("/")[-1],
                "abstract": abstract,
                "rdf_triples": triples
            })
    time.sleep(2 + random.random() * 2)

with open(path.mini_dataset_json, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

avg_triples = sum(len(d["rdf_triples"]) for d in dataset) / max(1, len(dataset))
print(f"\nDataset salvato con {len(dataset)} film")
print(f"Numero medio di triple per film: {avg_triples:.2f}")

bad_samples = sum(1 for d in dataset if any("\\" in t for t in d["rdf_triples"]))
if bad_samples > 0:
    print(f"Attenzione: {bad_samples} film contengono ancora caratteri speciali nei literal.")
else:
    print("Tutte le triple risultano pulite.")

print(f"\nDataset salvato con {len(dataset)} film")

