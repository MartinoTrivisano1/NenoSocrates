"""File centralizzato che concentra tutti i path dei file del progetto"""

import os

"""Percorsi cartelle"""
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
SCRIPT_DIR = os.path.join(ROOT, "script_dataset")
MODELS_DIR = os.path.join(ROOT, "models")
EVALUATION_SCRIPT_DIR = os.path.join(ROOT, "evaluation")
TRAIN_DIR = os.path.join(ROOT, "train")
EVALUATION_DATA_DIR = os.path.join(DATA_DIR, "evaluation")
config = os.path.join(ROOT, "config.py")
tuning_optuna = os.path.join(DATA_DIR,"Param_optuna")
results = os.path.join(DATA_DIR ,"results")


"""Percorsi cartella Data"""
tokenizer = os.path.join(DATA_DIR, "tokenizer")
corpus_txt = os.path.join(tokenizer, "bpe_corpus.txt")
mini_dataset_json = os.path.join(DATA_DIR, "dataset_movies.json")
final_dataset_json = os.path.join(DATA_DIR, "final_dataset.json")
formatted_tasks_json = os.path.join(DATA_DIR, "formatted_tasks.json")
tokenizer_json = os.path.join(tokenizer, "tokenizer.json")

"""Percorsi cartella Evaluation Script"""
evaluation_py = os.path.join(EVALUATION_SCRIPT_DIR, "evaluation.py")

"""Percorsi file struttura modello"""
layers = os.path.join(MODELS_DIR, "layers")
model_standard_py = os.path.join(MODELS_DIR, "model_t5_standard.py")
model_mla_rope_py = os.path.join(MODELS_DIR, "model_t5_mla_rope.py")
attention_py = os.path.join(layers, "attention.py")
feed_forward_py = os.path.join(layers, "feed_forward.py")
mla_attention_py = os.path.join(layers, "mla_attention.py")
positiona_encoding_py = os.path.join(layers, "positional_encoding.py")
rope_py = os.path.join(layers, "rope.py")


"""Percorsi parametri Optuna"""
optuna_standard = os.path.join(tuning_optuna, "optuna_best_mla_rope.json")
optuna_rope = os.path.join(tuning_optuna, "optuna_best_standard.json")


"""Percorsi cartella results"""
result_chechkpoints = os.path.join(results,"checkpoints")
evaluation_task = os.path.join(results, "evaluation")
evaluation_metrics = os.path.join(results, "evaluation_metrics")
result_logs = os.path.join(results, "logs")
result_plots = os.path.join(results, "plots")

#Checkpoints
best_mla_rope_model = os.path.join(MODELS_DIR,"checkpoints", "best_mla_rope_model.pt")
best_standard_model = os.path.join(MODELS_DIR,"checkpoints", "best_standard_model.pt")
#Evaluation
rdf2text_eval_json = os.path.join(evaluation_task, "rdf2text_eval.json")
text2rdf_eval_json = os.path.join(evaluation_task, "text2rdf_eval.json")
rdf_completion1_eval_json = os.path.join(evaluation_task, "rdf_completion1_eval.json")
rdf_completion2_eval_json = os.path.join(evaluation_task, "rdf_completion2_eval.json")

"""Percorsi Script dataset"""
get_movies_py = os.path.join(SCRIPT_DIR, "get_movies.py")
final_dataset_py = os.path.join(SCRIPT_DIR, "final_dataset.py")
task_formatting_py = os.path.join(SCRIPT_DIR, "task_formatting.py")
tokenizer_py = os.path.join(SCRIPT_DIR, "tokenizer.py")
span_masking = os.path.join(SCRIPT_DIR, "span_masking.py")

"""Percorsi cartella train"""
analyze_train = os.path.join(TRAIN_DIR, "analyze_training.py")
data_module_py = os.path.join(TRAIN_DIR, "datamodule.py")
optimizer = os.path.join(TRAIN_DIR, "optimizer.py")
scheduler = os.path.join(TRAIN_DIR, "scheduler.py")
utils_train = os.path.join(TRAIN_DIR, "utils_train.py")





