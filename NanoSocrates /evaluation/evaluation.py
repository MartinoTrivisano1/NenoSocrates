"""
Questo modulo esegue la valutazione completa dei modelli T5(Standard e MLA e RoPE) sui vari task.
Essa calcola:
    - LEU, ROUGE-1, ROUGE-L, METEOR (per RDF2Text)
    - Precision, Recall, F1 (per Text2RDF e RDFCompletion2)
    - Accuracy (per RDFCompletion1)
Implementa una funzione in cui tutte le metriche che sono state calcolate vengona visualizzate all'interno
di una tabella nel CLI
"""
import os
import re
import evaluate
import json
import torch
from tqdm import tqdm
from tokenizers import Tokenizer
from tabulate import tabulate
from config import ModelConfig
from models.model_t5_standard import T5Standard
from models.model_t5_mla_rope import T5_MLA_RoPE
import path
from bert_score import score as bert_score
from difflib import SequenceMatcher

cfg = ModelConfig()

bleu_metric = evaluate.load("bleu")
meteor_metric = evaluate.load("meteor")
rouge_metric = evaluate.load("rouge")

"Funzione di pulizia testo"
def clean_text(s: str):
    s = s.lower()
    s = re.sub(r"[^\w\s<>]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

"Calcolo delle metriche inerenti a RDF2Text"
def compute_text_metrics(references, hypotheses):
    filtered_pairs = [(clean_text(r), clean_text(h)) for r, h in zip(references, hypotheses)
                      if r.strip() and h.strip()]
    if not filtered_pairs:
        return {"BLEU": 0.0, "ROUGE-1": 0.0, "ROUGE-L": 0.0, "METEOR": 0.0}

    refs, hyps = zip(*filtered_pairs)
    try:
        bleu = bleu_metric.compute(predictions=list(hyps), references=list(refs), smooth=True)["bleu"] * 100
    except Exception:
        bleu = 0.0
    if bleu == 0.0 and any(len(h.split()) < 4 for h in hyps):
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        smoothie = SmoothingFunction().method4
        bleu = corpus_bleu([[r.split()] for r in refs], [h.split() for h in hyps], smoothing_function=smoothie) * 100
    meteor = meteor_metric.compute(predictions=list(hyps), references=list(refs))["meteor"] * 100
    rouge = rouge_metric.compute(predictions=list(hyps), references=list(refs))
    return {
        "BLEU": bleu,
        "ROUGE-1": rouge.get("rouge1", 0) * 100,
        "ROUGE-L": rouge.get("rougeL", 0) * 100,
        "METEOR": meteor
    }

"Calcolo delle metriche inerenti a Text2RDF e CONTNUEDRDF"
def compute_triple_metrics(preds, refs):
    P, R, F1 = bert_score(preds, refs, lang="en")
    return {
        "Precision": P.mean().item() * 100,
        "Recall": R.mean().item() * 100,
        "F1": F1.mean().item() * 100
    }


"Calcolo della metrica inerente a MASK"
def compute_accuracy(preds, refs):
    def normalize(text):
        return text.lower().strip().replace("", "")

    def soft_match(a, b, threshold=0.5):
        return SequenceMatcher(None, a, b).ratio() >= threshold

    correct = 0
    for p, r in zip(preds, refs):
        if soft_match(normalize(p), normalize(r)):
            correct += 1
    return {"Accuracy": 100 * correct / len(preds)}


"""
Funzione greedy che seleziona ad ogni passo il token con la prbabilità piu alta(argmax) e lo 
aggiunge alla sequenza corrente, che diventa input per il passo successivo
"""
def greedy_decode(model, src, tokenizer, device, max_len=cfg.max_len):
    model.eval()
    with torch.no_grad():
        pad_id = tokenizer.token_to_id("<pad>") or 0
        sot_id = tokenizer.token_to_id("<SOT>") or 1
        eot_id = tokenizer.token_to_id("<EOT>") or 2

        tgt = torch.tensor([[sot_id]], device=device)

        for _ in range(max_len):
            logits = model(src, tgt)
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            tgt = torch.cat([tgt, next_token.unsqueeze(0)], dim=1)
            if next_token.item() in [eot_id, pad_id]:
                break

        decoded = tokenizer.decode(tgt[0].tolist())
        for tok in ["<pad>", "<SOT>", "<EOT>"]:
            decoded = decoded.replace(tok, "")
        return decoded.strip()

"Inserisci il numero di esempi da prendere"
numero_esempi = 50

"""
Funzione che valuta le prestazione di un modello T5 (standard o MLA+RoPE)  su un determinato task.
La funzione:
1. Carica il modello corretto in base al tipo di attenzione specificato (standard o MLA+RoPE).
2. Recupera il checkpoint con i pesi migliori salvato durante il training.
3. Carica il dataset di test o validazione contenente coppie (input, output).
4. Per ciascun esempio, esegue la generazione dell’output tramite decodifica greedy:
   - converte l’input in token,
   - genera i token di output uno alla volta,
   - decodifica la sequenza risultante in testo leggibile.
5. Calcola le metriche appropriate in base al tipo di task:
   - RDF2Text → BLEU, ROUGE-1, ROUGE-L, METEOR
   - Text2RDF → BERTScore (Precision, Recall, F1)
   - MASK → Accuracy
   - CONTINUERDF → BERTScore (Precision, Recall, F1)
6. Restituisce un dizionario contenente i valori delle metriche principali.
"""
def evaluate_model(attention_type, task, dataset_path, device=None, num_samples=None):
    device = device or ("mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = Tokenizer.from_file(path.tokenizer_json)
    cfg = ModelConfig()
    cfg.attention_type = attention_type

    model = T5Standard(cfg) if attention_type == "standard" else T5_MLA_RoPE(cfg)

    ckpt_path = os.path.join(path.result_chechkpoints, f"best_{attention_type}_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        print(f"Checkpoint caricato (nuovo formato) — epoca {checkpoint.get('epoch', 'N/A')}")
    else:
        model.load_state_dict(checkpoint)
        print("Checkpoint caricato (vecchio formato)")

    model.to(device)
    model.eval()

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data if not num_samples or num_samples <= 0 else data[:num_samples]

    preds, refs = [], []
    for sample in tqdm(samples, desc=f"{attention_type.upper()} | {task}"):
        inp, ref = sample["input"], sample["output"]
        enc = tokenizer.encode(inp)
        src = torch.tensor(enc.ids).unsqueeze(0).to(device)
        pred_text = greedy_decode(model, src, tokenizer, device, max_len=cfg.max_len)
        preds.append(pred_text.strip())
        refs.append(ref.strip())

    preds = [p.replace("\n", " ").lower() for p in preds]
    refs = [r.replace("\n", " ").lower() for r in refs]

    if task == "RDF2Text":
        metrics = compute_text_metrics(refs, preds)
    elif task == "Text2RDF":
        metrics = compute_triple_metrics(preds, refs)
    elif task == "MASK":
        metrics = compute_accuracy(preds, refs)
    elif task == "CONTINUERDF":
        metrics = compute_triple_metrics(preds, refs)
    else:
        raise ValueError(f"Unknown task: {task}")

    for k in ["BLEU", "ROUGE-1", "ROUGE-L", "METEOR", "Precision", "Recall", "F1", "Accuracy"]:
        metrics.setdefault(k, 0.0)
    return metrics

"""
Esegue la valutazione completa del modello su tutti i task del dataset di test.

La funzione:
1. Carica il dataset di test (full_testset.json) che contiene esempi di diversi task.
2. Suddivide automaticamente gli esempi in base al tipo di task:
   - <RDF2Text> → generazione di testo da triple RDF
   - <Text2RDF> → generazione di triple RDF da testo
   - <CONTINUERDF> → completamento di triple RDF parziali
   - <MASK> → ricostruzione di token mascherati
3. Per ogni task:
   - Crea un file temporaneo con solo gli esempi relativi a quel task.
   - Richiama la funzione `evaluate_model()` per calcolare le metriche corrispondenti.
4. Aggrega tutti i risultati in una tabella formattata e li mostra a schermo con:
   - BLEU, ROUGE, METEOR per RDF2Text
   - Precision, Recall, F1 (BERTScore) per Text2RDF e CONTINUERDF
   - Accuracy per MASK
"""

def run_full_evaluation(attention_type):
    print(f"\nAvvio valutazione modello: {attention_type.upper()}")

    results_dir = os.path.join(path.results, "evaluation_metrics")
    os.makedirs(results_dir, exist_ok=True)

    test_path = os.path.join(path.evaluation_task, "full_testset.json")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"File di test non trovato: {test_path}")

    with open(test_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tasks = {"RDF2Text": [], "Text2RDF": [], "MASK": [], "CONTINUERDF": []}
    for ex in data:
        inp = ex["input"]
        if "<RDF2Text>" in inp:
            tasks["RDF2Text"].append(ex)
        elif "<Text2RDF>" in inp:
            tasks["Text2RDF"].append(ex)
        elif "<CONTINUERDF>" in inp:
            tasks["CONTINUERDF"].append(ex)
        elif "<MASK>" in inp:
            tasks["MASK"].append(ex)

    results = {}
    for task, subset in tasks.items():
        if not subset:
            print(f"Nessun esempio trovato per {task}")
            continue
        tmp_path = os.path.join(results_dir, f"tmp_{task}.json")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(subset, f, indent=2, ensure_ascii=False)

        results[task] = evaluate_model(attention_type, task, tmp_path)

    headers = ["Task", "BLEU", "ROUGE-1", "ROUGE-L", "METEOR", "Precision", "Recall", "F1", "Accuracy"]
    table = []

    for task, metrics in results.items():
        row = [task]

        if task == "RDF2Text":
            keys_to_show = ["BLEU", "ROUGE-1", "ROUGE-L", "METEOR"]
        elif task == "Text2RDF":
            keys_to_show = ["Precision", "Recall", "F1"]
        elif task == "MASK":
            keys_to_show = ["Accuracy"]
        elif task == "CONTINUERDF":
            keys_to_show = ["Precision", "Recall", "F1"]
        else:
            keys_to_show = []

        for key in headers[1:]:
            if key in keys_to_show:
                val = metrics.get(key, "-")
                row.append(f"{val:.2f}" if isinstance(val, (int, float)) else val)
            else:
                row.append("-")
        table.append(row)

    print(f"\n RISULTATI FINALI — {attention_type.upper()}")
    print(tabulate(table, headers=headers, tablefmt="fancy_grid", numalign="center", floatfmt=".2f"))

    save_path = os.path.join(results_dir, f"evaluation_{attention_type}.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\nRisultati salvati in: {save_path}")

    return results