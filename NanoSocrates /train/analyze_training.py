"""
Questo script fornisce informazioni per la visualizzazione e il confronto dei risultati di training dei modelli
implementati(Standard, MLARoPE) addestrati nel framework NAnoSocrates
"""
import os
import json
import matplotlib.pyplot as plt
import path
import numpy as np

"""Funzione che mi permette di avere una curva smussata"""
def smooth_curve(values, weight=0.9):
    smoothed = []
    last = values[0]
    for val in values:
        smoothed_val = last * weight + (1 - weight) * val
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


"""Funzione che permette di salvare e visualizzare a schermo il grafico(train e validation loss) per un singolo 
 modello specificato nel main """
def plot_single_training(attention_type: str):
    log_path = os.path.join(path.result_logs, f"training_log_{attention_type}.json")

    if not os.path.exists(log_path):
        print(f"Nessun file log trovato per {attention_type}: {log_path}")
        return

    with open(log_path, "r", encoding="utf-8") as f:
        logs = json.load(f)

    if not logs or not logs[-1].get("history"):
        print(f"Nessun dato di training disponibile per {attention_type}")
        return

    "Estrazione dei dati di training e validazione dall’ultima run"
    history = logs[-1]["history"]
    epochs = [h["epoch"] for h in history]
    train_loss = [h["loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    smooth_train = smooth_curve(train_loss, weight=0.9)
    smooth_val = smooth_curve(val_loss, weight=0.9)

    best_idx = np.argmin(val_loss)
    best_epoch = epochs[best_idx]
    best_val = val_loss[best_idx]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, smooth_train, label="Train Loss (smoothed)", linewidth=2.5, color="#1f77b4")
    plt.plot(epochs, smooth_val, label="Validation Loss (smoothed)", linewidth=2.5, color="#ff7f0e")
    plt.scatter(best_epoch, best_val, color="red", edgecolors="black", zorder=5, s=60, label="Best Val Loss")
    plt.text(best_epoch, best_val + 0.05, f"{best_val:.2f}", fontsize=9, color="red", weight="bold")

    plt.title(f"Training Curve — {attention_type.upper()}", fontsize=14)
    plt.xlabel("Epoche", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    save_path = os.path.join(path.result_plots, f"loss_curve_{attention_type}_smoothed.png")
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"\nGrafico del modello '{attention_type}' salvato in: {save_path}")

    history = logs[-1]["history"]
    epochs = [h["epoch"] for h in history]
    train_loss = [h["loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_loss, label="Train Loss", marker="o", linewidth=2, color="#1f77b4")
    plt.plot(epochs, val_loss, label="Validation Loss", marker="o", linewidth=2, color="#ff7f0e")




