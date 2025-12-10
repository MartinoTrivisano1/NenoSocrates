"""
Questo è il file cuore del Framework NanoSocrates poichè permette di eseguire tutta la pipeline dalla inizializzazione del dataset
alla valutazione permettendo di avere anche la scelta di usare il dataset salvato in memoria oppure di ricostruirlo.
La ricostruzione del dataset avviene mediante l'inserimento di film che devono essere richiesti all'endpoint
nel parametro limit.
"""
import os
import json
from tokenizers import Tokenizer
from config import ModelConfig
import path
from train.analyze_training import plot_single_training
import subprocess
from train.trainer import fit
from train.utils_train import set_seed
from evaluation.evaluation import run_full_evaluation


def run_get_movies(limit=1000):
    print(f"\n[1/6] Download DBpedia dataset ({limit} films)")
    subprocess.run(["python3", path.get_movies_py, str(limit)], check=True)
    print("Download completato.")


def run_final_dataset():
    print("\n[2/6] Creazione dataset finale")
    subprocess.run(["python3", path.final_dataset_py], check=True)
    print("Dataset finale creato.")


def run_task_formatting(masking_type="mlm"):
    print(f"\n[3/6] Formattazione dataset per tasks")
    subprocess.run(["python3", path.task_formatting_py, masking_type], check=True)
    print("Dataset formattato.")


def run_tokenizer_training():
    print("\n[4/6] Addestramento Tokenizer BPE")
    subprocess.run(["python3", path.tokenizer_py], check=True)
    print("Tokenizer addestrato e salvato.")


def run_training(attention_type: str, num_epochs: int, batch_size: int):
    print(f"\n[5/6] Training Modello ({attention_type.upper()})")
    cfg = ModelConfig()
    cfg.attention_type = attention_type
    cfg.num_epochs = num_epochs
    cfg.batch_size = batch_size
    set_seed(cfg.seed)
    tokenizer = Tokenizer.from_file(path.tokenizer_json)
    history = fit(cfg, tokenizer)
    log_path = os.path.join(path.result_logs, f"training_log_{attention_type}.json")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_entry = {
        "model": attention_type,
        "num_epochs": cfg.num_epochs,
        "batch_size": cfg.batch_size,
        "history": history,
    }
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []
    else:
        logs = []
    logs.append(log_entry)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=4)
    print(f"Log di training salvato in: {log_path}")
    src_ckpt = os.path.join(path.result_chechkpoints, f"best_{attention_type}.pt")
    dst_ckpt = os.path.join(path.result_chechkpoints, f"best_{attention_type}_model.pt")
    if os.path.exists(src_ckpt):
        os.rename(src_ckpt, dst_ckpt)
    print("Training completato.")
    return dst_ckpt

def run_evaluation(attention_type: str):
    print(f"\n[6/6] Valutazione Modello ({attention_type.upper()})")
    run_full_evaluation(attention_type)


def run_training_pipeline():
    print("NANO-SOCRATES: FULL TRAINING PIPELINE")
    print("\nVuoi generare il dataset e il tokenizer o usare la configurazione salvata?")
    print("1. Sì — esegui tutta la pipeline (dataset + tokenizer + training)")
    print("2. No — usa dataset e tokenizer già esistenti e inizia subito il training")
    mode = input("Inserisci 1 o 2: ").strip()
    if mode == "1":
        print("\nEsecuzione completa della pipeline: dataset + tokenizer + training.")
        limit = input("Quanti film scaricare da DBpedia? (default=1000): ").strip()
        try:
            limit = int(limit) if limit else 1000
        except ValueError:
            print("Valore non valido, uso quello di default (1000).")
            limit = 1000
        run_get_movies(limit)
        run_final_dataset()
        run_task_formatting()
        run_tokenizer_training()
    elif mode == "2":
        print("\nSalto creazione dataset e tokenizer — uso quelli esistenti.")
        if not os.path.exists(path.formatted_tasks_json):
            print(f"Dataset non trovato: {path.formatted_tasks_json}")
            exit(1)
        if not os.path.exists(path.tokenizer_json):
            print(f"Tokenizer non trovato: {path.tokenizer_json}")
            exit(1)
    else:
        print("Scelta non valida. Uscita.")
        exit(1)
    print("Seleziona il modello da addestrare")
    print("1. Standard Attention")
    print("2. MLA + RoPE")
    choice = input("Inserisci il numero corrispondente al modello (1-2): ").strip()
    mapping = {
        "1": "standard",
        "2": "mla_rope",
    }
    if choice not in mapping:
        print("Scelta non valida. Riprova con 1, 2 o 3.")
    attention_type = mapping[choice]
    print("\nImposta i parametri di training:")
    num_epochs = input("Numero di epoche (default=3): ").strip()
    batch_size = input("Batch size (default=16): ").strip()
    try:
        num_epochs = int(num_epochs) if num_epochs else 3
        batch_size = int(batch_size) if batch_size else 16
    except ValueError:
        print("Valori non validi, uso quelli di default (epochs=3, batch_size=16).")
        num_epochs, batch_size = 3, 16
    run_training(attention_type, num_epochs, batch_size)
    plot_single_training(attention_type)
    run_evaluation(attention_type)
    print("\nPipeline completata.")


if __name__ == "__main__":
    print("NANO-SOCRATES: FULL PIPELINE")
    print("Vuoi effettuare una valutazione del modello o un training?")
    print("1. Training")
    print("2. Valutazione")
    choice = input("Inserisci 1 o 2 : ").strip()
    if choice == "1":
        run_training_pipeline()
    elif choice == "2":
        print("\nDi che modello vuoi fare la valutazione?")
        print("1. Standard Attention")
        print("2. MLA + RoPE")
        model_choice = input("Inserisci 1 o 2: ").strip()
        mapping = {
            "1": "standard",
            "2": "mla_rope",
        }
        if model_choice not in mapping:
            print("Scelta non valida. Riprova con 1 o 2.")
            exit(1)
        attention_type = mapping[model_choice]
        print(f"\nAvvio valutazione per il modello: {attention_type.upper()}")
        run_evaluation(attention_type)
    else:
        print("Scelta non valida. Uscita.")
        exit(1)







