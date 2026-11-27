"""
ENTRAÎNEMENT ÉQUILIBRÉ — ÉTAPE 1 : FINE-TUNING DES 4 MODÈLES BERT
===================================================================
Phase 0 — tirage des œuvres. Pour neutraliser les différences de taille et de composition entre
périodes, le script tire d'abord des échantillons d'ŒUVRES ENTIÈRES (mêmes règles que step_t1 ; plus
besoin de step_t0 ni step_t1) :
  Jeu A : même masse de tokens dans toutes les périodes (la plus petite période, composition naturelle).
  Jeu B : même masse et composition de genres quasi identique (genres rares écartés, budget x 1,2).
  Sous-corpus DISJOINTS : une période assez fournie donne plusieurs sous-corpus (jusqu'à
  --max-sous-corpus), sans aucune œuvre commune ; un sous-corpus supplémentaire n'est accepté que s'il
  atteint la masse cible et reste à moins de --ecart-max points de la composition cible.
  Le tirage est enregistré dans selection_oeuvres.csv (dossier de sortie) et réutilisé aux lancements
  suivants (--retirer pour le refaire, --tirage-seul pour s'arrêter après).
Phases suivantes — fine-tuning, comme bert1_finetune_models.py (MLM, embeddings + 6 premières couches
gelés, mêmes hyperparamètres, mêmes 4 modèles de départ), sur chaque (jeu, sous-corpus, période).

Ce qui change par rapport à bert1
  - Texte : seulement les œuvres sélectionnées (mêmes TEI, même extracteur, même nettoyage léger,
    même segmentation en phrases que bert1).
  - Nombre d'epochs : IDENTIQUE pour toutes les périodes d'un lancement. bert1 compensait
    la différence de taille entre périodes par des epochs adaptatifs ; les corpus étant
    maintenant de même taille, ce mécanisme n'a plus lieu d'être et ferait varier le nombre
    d'epochs pour un écart de quelques lignes. Par défaut : valeur de get_adaptive_epochs
    pour le plus petit corpus du lancement (--epochs pour l'imposer ; à imposer aussi pour un
    lancement partiel afin de rester comparable aux autres).
  - Tout le reste (gel, LR 5e-5, batch 16, FP16, 5 % de validation, arrêt anticipé, graine 42)
    est inchangé.

Entrées : corpus/manifest.csv, œuvres de corpus/by_work/ (le tirage est fait ici, phase 0) (pour retrouver
          le TEI de chaque œuvre), TEI sources (config.SOURCE_DIR).
Sorties (cluster_devolution/corpus/modele_bert_finetune/) :
    <jeu>/s<k>/<modèle>/<période>/   modèle fine-tuné (+ tokenizer)
    logs/                            main.log (main_<tag>.log en parallèle) + un log par (jeu, sous-corpus, modèle, période)
    training_summary.csv             une ligne par modèle terminé
    cache_segments/<période>.jsonl   phrases des œuvres sélectionnées (cache de travail, réutilisé
                                     tant que la sélection ne change pas ; supprimable)
Le corpus phrase-par-ligne d'un (jeu, sous-corpus, période) est écrit dans un fichier temporaire
supprimé dès que les modèles demandés l'ont utilisé.

RÈGLE DE PROPRETÉ : sans --resume, les sorties précédentes des combinaisons demandées sont
supprimées (modèle, log, ligne du résumé) après 10 s d'avertissement (--yes pour sauter l'attente).
--resume : saute les modèles terminés et reprend un entraînement interrompu.

Nombre d'entraînements = (nombre de combinaisons jeu x sous-corpus x période de la sélection) x 4 modèles.

Usage :
    python3 pipeline_2/step1_finetune_bert.py --prepare-only            # cache des phrases seulement
    python3 pipeline_2/step1_finetune_bert.py --jeux B --sous-corpus 1
    python3 pipeline_2/step1_finetune_bert.py --jeux A B --models camembert-base dalembert
    python3 pipeline_2/step1_finetune_bert.py --jeux B --sous-corpus 1 --periodes 1700-1710 --epochs 4
    python3 pipeline_2/step1_finetune_bert.py --resume
"""

import argparse
import contextlib
import csv
import fcntl
import gc
import hashlib
import html
import inspect
import json
import logging
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from pathlib import Path

# Script autonome : config.py et tei_cleaning_common.py sont cherchés à côté du script, dans PIPELINE_CODE_DIR,
# dans cluster_devolution/ puis dans le pipeline d'origine (même corpus).
_ici = Path(__file__).resolve().parent
_CODE_DIRS = ([Path(os.environ["PIPELINE_CODE_DIR"])] if os.environ.get("PIPELINE_CODE_DIR") else []) + [
    _ici, _ici.parent,
    Path("/data/corpora/mdejurquet/cluster_devolution"),
    Path("/data/corpora/mdejurquet/Simplified_pipeline_ahead_of_their_time"),
    Path("/data/corpora/mdejurquet/Simplified_pipeline_ahead_of_their_time/preparation_corpus")]
for _d in reversed([d for d in _CODE_DIRS if d.is_dir()]):
    sys.path.insert(0, str(_d))
try:
    import config
    import tei_cleaning_common as tcc
    from corpus_common import RE_MOTS, strip_elision
except ModuleNotFoundError as e:
    sys.exit(f"{e} — module introuvable (cherché dans : {', '.join(map(str, _CODE_DIRS))}). "
             "Définir PIPELINE_CODE_DIR=<dossier contenant config.py et tei_cleaning_common.py>.")
PIPELINE2_OUT = Path(os.environ.get("PIPELINE_OUT_DIR", "/data/corpora/mdejurquet/cluster_devolution/corpus"))      # résultats : cluster_devolution/corpus/

# ==============================================================================
# CONFIG
# ==============================================================================

OUT_ROOT = Path(os.environ.get("PIPELINE_BERT_OUT",
                          "/data/corpora/mdejurquet/cluster_devolution/corpus/modele_bert_finetune"))
LOG_DIR = OUT_ROOT / "logs"
CACHE_DIR = OUT_ROOT / "cache_segments"
TMP_CORPUS_DIR = OUT_ROOT / "tmp_corpus"
SUMMARY_CSV = OUT_ROOT / "training_summary.csv"
HF_CACHE = OUT_ROOT / "hf_cache"
HF_DS_CACHE = HF_CACHE / "datasets"          # cache `datasets` : un dossier par processus quand --tag est utilisé
os.environ["HF_HOME"] = str(HF_CACHE)           # avant tout import de transformers/datasets
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")      # terminal : pas de barres de téléchargement

MODELS = {                                       # identiques à bert1
    "camembert-base": "camembert-base",
    "dalembert": os.environ.get("PIPELINE_DALEMBERT_PATH",
                                "/data/corpora/mdejurquet/local_models/dalembert_safetensors"),
    "flaubert-base-cased": "flaubert/flaubert_base_cased",
    "bert-europeana": "dbmdz/bert-base-french-europeana-cased",
}

# Segmentation (identique à bert1)
MIN_WORDS = 4
MAX_WORDS = 120
LONG_SEGMENT_MODE = "split"

# Entraînement (identique à bert1)
MAX_LENGTH = 256
N_FREEZE = 6
BATCH_SIZE = 16
LEARNING_RATE = 5e-5
EVAL_FRACTION = 0.05
EARLY_STOPPING_PATIENCE = 2
PROGRESS_EVERY = 1000
FP16 = True
EVALS_PER_EPOCH = 4              # évaluations (et sauvegardes) par epoch
SEED = 42

main_log = logging.getLogger("b1")


def make_logger(name: str, path: Path, mode: str, console: bool = True) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    fh = logging.FileHandler(path, encoding="utf-8", mode=mode)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ==============================================================================
# EXTRACTION + NETTOYAGE LÉGER + SEGMENTATION (identiques à bert1)
# ==============================================================================

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+")
WHITESPACE_RE = re.compile(r"\s+")


def light_clean(raw: str) -> str:
    t = html.unescape(raw)
    t = tcc.RE_RESIDUAL_TAG.sub(" ", t)
    t = t.replace("ſ", "s").replace("’", "'").replace("‘", "'")
    t = t.replace("«", " ").replace("»", " ")
    return WHITESPACE_RE.sub(" ", t).strip()


def segment_for_mlm(text: str) -> list:
    if not text:
        return []
    segments = []
    for s in SENTENCE_SPLIT_RE.split(text):
        s = s.strip()
        if not s:
            continue
        words = s.split()
        n = len(words)
        if n < MIN_WORDS:
            continue
        if n <= MAX_WORDS:
            segments.append(s)
        elif LONG_SEGMENT_MODE == "split":
            for i in range(0, n, MAX_WORDS):
                piece = words[i:i + MAX_WORDS]
                if len(piece) >= MIN_WORDS:
                    segments.append(" ".join(piece))
    return segments


def _extract_segments(args):
    filename, path_str = args
    try:
        raw, _ = tcc.extract_body_text(Path(path_str))
        return filename, segment_for_mlm(light_clean(raw)), None
    except Exception as e:
        return filename, [], str(e)


_SOURCE_INDEX = None


def resolve_source(filename: str):
    global _SOURCE_INDEX
    direct = config.SOURCE_DIR / filename
    if direct.exists():
        return direct
    if _SOURCE_INDEX is None:
        _SOURCE_INDEX = {}
        for p in config.SOURCE_DIR.rglob("*.tei"):
            _SOURCE_INDEX.setdefault(p.name, p)
    return _SOURCE_INDEX.get(filename)


# ==============================================================================
# CACHE DES PHRASES DES ŒUVRES SÉLECTIONNÉES (un fichier par période)
# ==============================================================================

def build_period_cache(period: str, filenames: list, workers: int) -> Path:
    """Un .jsonl par période : une ligne = {"f": nom du TEI, "s": [phrases]}. Réutilisé tant
    que l'ensemble d'œuvres et les paramètres de segmentation sont identiques."""
    out = CACHE_DIR / f"{period}.jsonl"
    marker = CACHE_DIR / f"{period}.done"
    fp = hashlib.md5(json.dumps([sorted(filenames), MIN_WORDS, MAX_WORDS, LONG_SEGMENT_MODE]).encode()).hexdigest()
    if out.exists() and marker.exists():
        try:
            if json.loads(marker.read_text(encoding="utf-8")).get("fingerprint") == fp:
                main_log.info(f"  [{period}] cache à jour ({len(filenames):,} œuvres)")
                return out
        except (OSError, json.JSONDecodeError):
            pass
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        marker.unlink()
    todo, n_missing = [], 0
    for fn in filenames:
        p = resolve_source(fn)
        if p is None:
            n_missing += 1
            main_log.warning(f"  [{period}] TEI introuvable : {fn}")
        else:
            todo.append((fn, str(p)))
    main_log.info(f"  [{period}] extraction de {len(todo):,} œuvres ({n_missing} introuvables)")
    tmp = out.with_name(out.name + ".tmp")
    n_seg = n_err = 0
    t0 = time.time()
    with tmp.open("w", encoding="utf-8") as f, Pool(workers) as pool:
        for i, (fn, segs, err) in enumerate(pool.imap(_extract_segments, todo, chunksize=2), 1):
            if err:
                n_err += 1
                main_log.warning(f"  [{period}] erreur {fn} : {err}")
                continue
            f.write(json.dumps({"f": fn, "s": segs}, ensure_ascii=False) + "\n")
            n_seg += len(segs)
            if i % 200 == 0:
                main_log.info(f"  [{period}] {i:,}/{len(todo):,} œuvres, {n_seg:,} phrases, "
                              f"reste ~{(time.time() - t0) / i * (len(todo) - i) / 60:.1f} min")
    os.replace(tmp, out)
    marker.write_text(json.dumps({"fingerprint": fp, "n_files": len(todo), "n_missing": n_missing,
                                  "n_segments": n_seg, "n_errors": n_err}), encoding="utf-8")
    main_log.info(f"  [{period}] ✓ {n_seg:,} phrases ({n_err} erreurs)")
    return out


def write_combo_corpus(cache_path: Path, wanted: set, out_path: Path):
    """Écrit les phrases des œuvres `wanted` (une phrase par ligne). Renvoie (n_lignes, n_mots, n_œuvres)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_lines = n_words = n_works = 0
    with cache_path.open(encoding="utf-8") as f, out_path.open("w", encoding="utf-8") as g:
        for line in f:
            d = json.loads(line)
            if d["f"] not in wanted:
                continue
            n_works += 1
            for s in d["s"]:
                g.write(s + "\n")
                n_lines += 1
                n_words += s.count(" ") + 1
    return n_lines, n_words, n_works


# ==============================================================================
# GEL DES COUCHES (identique à bert1)
# ==============================================================================

def freeze_lower_layers(model, n_freeze: int, logger: logging.Logger):
    base = model.base_model
    if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
        for p in base.embeddings.parameters():
            p.requires_grad = False
        for layer in base.encoder.layer[:n_freeze]:
            for p in layer.parameters():
                p.requires_grad = False
        logger.info(f"  Gel (BERT/RoBERTa) : embeddings + {n_freeze} premières couches encoder")
    elif hasattr(base, "attentions") and hasattr(base, "ffns"):
        for p in base.embeddings.parameters():
            p.requires_grad = False
        n = min(n_freeze, len(base.attentions))
        for i in range(n):
            for p in base.attentions[i].parameters():
                p.requires_grad = False
            for p in base.ffns[i].parameters():
                p.requires_grad = False
        for attr in ("layer_norm1", "layer_norm2"):
            if hasattr(base, attr):
                ln_list = getattr(base, attr)
                for i in range(min(n_freeze, len(ln_list))):
                    for p in ln_list[i].parameters():
                        p.requires_grad = False
        logger.info(f"  Gel (XLM/FlauBERT) : embeddings + {n} premières couches attentions/ffns")
    else:
        for p in base.embeddings.parameters():
            p.requires_grad = False
        logger.warning("  Structure d'encoder non reconnue — gel des embeddings uniquement")


def get_adaptive_epochs(n_lines: int) -> int:
    """Même barème que bert1, appliqué ici une seule fois (plus petit corpus du lancement)."""
    if n_lines < 700_000:
        return 4
    elif n_lines < 1_400_000:
        return 3
    elif n_lines < 2_200_000:
        return 2
    return 1


# ==============================================================================
# SORTIES : nettoyage, résumé
# ==============================================================================

def already_trained(out_dir: Path) -> bool:
    return (out_dir / "model.safetensors").exists() or (out_dir / "pytorch_model.bin").exists()


def combo_dir(jeu, k, model_name, period) -> Path:
    return OUT_ROOT / jeu / f"s{k}" / model_name / period


def combo_log(jeu, k, model_name, period) -> Path:
    return LOG_DIR / f"{jeu}_s{k}_{model_name}_{period}.log"


@contextlib.contextmanager
def summary_lock():
    """Verrou entre processus (plusieurs lancements en parallèle sur des GPU différents)."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / ".summary.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def read_summary():
    if not SUMMARY_CSV.exists():
        return []
    with SUMMARY_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_summary(rows):
    if not rows:
        if SUMMARY_CSV.exists():
            SUMMARY_CSV.unlink()
        return
    tmp = SUMMARY_CSV.with_name(SUMMARY_CSV.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, SUMMARY_CSV)


def clean_previous_run(jeu, k, model_name, period):
    d = combo_dir(jeu, k, model_name, period)
    if d.exists():
        shutil.rmtree(d)
    lf = combo_log(jeu, k, model_name, period)
    if lf.exists():
        lf.unlink()
    with summary_lock():
        rows = read_summary()
        kept = [r for r in rows if not (r["jeu"] == jeu and int(r["sous_corpus"]) == k
                                        and r["model"] == model_name and r["period"] == period)]
        if len(kept) != len(rows):
            write_summary(kept)


def append_summary_row(row: dict):
    with summary_lock():
        rows = read_summary()
        rows.append({k: str(v) for k, v in row.items()})
        write_summary(rows)


# ==============================================================================
# ENTRAÎNEMENT D'UN (JEU, SOUS-CORPUS, MODÈLE, PÉRIODE)
# ==============================================================================

def make_tokenize_fn(tokenizer):
    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH)
    return tokenize_fn


def train_one(jeu, k, model_name, model_id, period, corpus_path: Path, epochs: int, resume: bool, info: dict):
    import torch
    from datasets import load_dataset, disable_progress_bars
    disable_progress_bars()
    import transformers
    transformers.logging.set_verbosity_error()
    from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling,
                              EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments)

    out_dir = combo_dir(jeu, k, model_name, period)
    if already_trained(out_dir):
        main_log.info(f"[{jeu}/s{k}/{model_name}/{period}] déjà entraîné — ignoré (--resume)")
        return False
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = make_logger(f"b1_{jeu}_{k}_{model_name}_{period}", combo_log(jeu, k, model_name, period),
                         "a" if resume else "w", console=False)     # détail dans le log du modèle ; le terminal ne montre que le suivi global
    logger.info(f"=== jeu {jeu} / s{k} / {model_name} / {period} ===")
    main_log.info(f"▶ [{info.get('rang', '?')}] {jeu}/s{k}/{model_name}/{period} : {info['n_works']} œuvres, "
                  f"~{info['n_words'] / 1e6:.1f} M mots, {epochs} epochs")
    t_start = time.time()

    class FileLoggingCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self._t0 = time.time()
            self._decile = 0

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % PROGRESS_EVERY == 0 and state.max_steps:
                el = time.time() - self._t0
                rate = state.global_step / el if el > 0 else 0
                eta = (state.max_steps - state.global_step) / rate / 60 if rate else 0
                logger.info(f"  progression : {state.global_step:,}/{state.max_steps:,} pas "
                            f"({100 * state.global_step / state.max_steps:.1f} %), "
                            f"{rate:.1f} pas/s, reste ~{eta:.0f} min")
            # terminal : une ligne par tranche de 10 % du modèle en cours
            if state.max_steps:
                decile = int(10 * state.global_step / state.max_steps)
                if decile > self._decile:
                    self._decile = decile
                    el = time.time() - self._t0
                    eta = el / state.global_step * (state.max_steps - state.global_step) / 60
                    main_log.info(f"    [{info.get('rang', '?')}] {jeu}/s{k}/{model_name}/{period} : "
                                  f"{10 * decile} % (reste ~{eta:.0f} min pour ce modèle)")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                logger.info(f"[step {state.global_step}] " + ", ".join(
                    f"{kk}={v:.4f}" if isinstance(v, float) else f"{kk}={v}" for kk, v in logs.items()))

    raw_ds = load_dataset("text", data_files=str(corpus_path))["train"]
    n_lines = len(raw_ds)
    logger.info(f"Corpus : {n_lines:,} lignes, {info['n_works']} œuvres, ~{info['n_words']:,} mots")
    split = raw_ds.train_test_split(test_size=EVAL_FRACTION, seed=SEED)
    train_ds, eval_ds = split["train"], split["test"]
    logger.info(f"Epochs : {epochs}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForMaskedLM.from_pretrained(model_id, use_safetensors=True)
    except (OSError, EnvironmentError):
        logger.warning("Pas de .safetensors, tentative .bin (nécessite torch>=2.6)")
        model = AutoModelForMaskedLM.from_pretrained(model_id, use_safetensors=False)
    freeze_lower_layers(model, N_FREEZE, logger)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    logger.info(f"Device : {device}")

    tok_fn = make_tokenize_fn(tokenizer)
    train_tok = train_ds.map(tok_fn, batched=True, remove_columns=["text"], num_proc=4)
    eval_tok = eval_ds.map(tok_fn, batched=True, remove_columns=["text"], num_proc=4)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

    steps_per_epoch = max(1, len(train_tok) // BATCH_SIZE)
    eval_save_steps = max(50, steps_per_epoch // EVALS_PER_EPOCH)
    logger.info(f"steps_per_epoch={steps_per_epoch}, eval/save toutes les {eval_save_steps} steps")

    kwargs = dict(
        output_dir=str(out_dir), overwrite_output_dir=True, num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE, logging_steps=max(20, eval_save_steps // 5),
        eval_steps=eval_save_steps, save_strategy="steps", save_steps=eval_save_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to=[], fp16=FP16 and device.type == "cuda",
        dataloader_num_workers=4, dataloader_pin_memory=True, group_by_length=True,
        disable_tqdm=True, seed=SEED,
    )
    strat_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters \
        else "evaluation_strategy"
    kwargs[strat_key] = "steps"
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(kk for kk in kwargs if kk not in accepted)
    if dropped:
        logger.warning(f"Arguments non supportés par cette version de transformers, ignorés : {dropped}")
    kwargs = {kk: v for kk, v in kwargs.items() if kk in accepted}
    trainer = Trainer(
        model=model, args=TrainingArguments(**kwargs), train_dataset=train_tok, eval_dataset=eval_tok,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE),
                   FileLoggingCallback()],
    )

    try:                                   # le terminal ne montre que le suivi global (détail : log du modèle)
        from transformers.trainer_callback import PrinterCallback
        trainer.remove_callback(PrinterCallback)
    except Exception:
        pass

    checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if resume and checkpoints:
        logger.info(f"Reprise depuis le checkpoint : {checkpoints[-1].name}")
        result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]))
    else:
        result = trainer.train()
    eval_result = trainer.evaluate()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    duration = time.time() - t_start
    logger.info(f"✓ Terminé en {duration / 60:.1f} min — train_loss={result.training_loss:.4f}, "
                f"eval_loss={eval_result['eval_loss']:.4f}")
    main_log.info(f"  ✓ [{info.get('rang', '?')}] {jeu}/s{k}/{model_name}/{period} : eval_loss={eval_result['eval_loss']:.3f} "
                  f"({duration / 60:.0f} min)")
    append_summary_row({
        "jeu": jeu, "sous_corpus": k, "model": model_name, "period": period,
        "n_works": info["n_works"], "n_lines": n_lines, "n_words": info["n_words"], "epochs": epochs,
        "train_loss": round(result.training_loss, 4), "eval_loss": round(eval_result["eval_loss"], 4),
        "duration_min": round(duration / 60, 1), "device": str(device),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    for ck in out_dir.glob("checkpoint-*"):
        shutil.rmtree(ck, ignore_errors=True)
    for ds in (train_tok, eval_tok, raw_ds):
        try:
            ds.cleanup_cache_files()
        except Exception:
            pass
    del model, trainer, train_tok, eval_tok, raw_ds, train_ds, eval_ds, split
    gc.collect()
    shutil.rmtree(HF_DS_CACHE, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True



# ==============================================================================
# TIRAGE DES ŒUVRES (jeux A et B, sous-corpus disjoints) — mêmes règles que step_t1
# ==============================================================================

def count_tokens(path: str) -> int:
    """Tokens d'entraînement Word2Vec (RE_MOTS + strip_elision, mots >= 3 lettres) : l'unité du budget."""
    n = 0
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                n += len(strip_elision(RE_MOTS.findall(line)))
    except OSError:
        return -1
    return n


def work_path(row: dict) -> str:
    p = row.get("output_path", "")
    if p and Path(p).exists():
        return p
    return str(config.BY_WORK_DIR / row["period"] / row["macro_genre"] / (Path(row["filename"]).stem + ".txt"))


def load_works(manifest: Path, workers: int):
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["period"] in config.PERIODS]
    paths = [work_path(r) for r in rows]
    main_log.info(f"{len(rows):,} œuvres dans {manifest} — comptage des tokens ({workers} processus)...")
    with Pool(workers) as pool:
        counts = pool.map(count_tokens, paths, chunksize=20)
    works, bad = [], 0
    for r, pth, c in zip(rows, paths, counts):
        if c <= 0:
            bad += 1
            continue
        works.append((r["period"], r["macro_genre"], r["filename"], pth, c))
    if bad:
        main_log.warning(f"  {bad:,} œuvres vides ou illisibles ignorées")
    return works


def allocate(shares: dict, budget: float, avail: dict) -> dict:
    quota = {g: 0.0 for g in shares}
    free = set(shares)
    left = budget
    while free and left > 1:
        tot = sum(shares[g] for g in free)
        capped = [g for g in free if quota[g] + left * shares[g] / tot >= avail.get(g, 0)]
        if not capped:
            for g in free:
                quota[g] += left * shares[g] / tot
            left = 0
            break
        for g in capped:
            left -= avail.get(g, 0) - quota[g]
            quota[g] = float(avail.get(g, 0))
            free.discard(g)
    return quota


def pick_works(cell: list, quota: float, tol: float, rng) -> list:
    if quota >= 0.999 * sum(w[4] for w in cell):
        return list(cell)
    order = rng.permutation(len(cell))
    out, cum = [], 0
    for i in order:
        if cum >= quota * (1 - tol):
            break
        if cum + cell[i][4] <= quota * (1 + tol):
            out.append(cell[i])
            cum += cell[i][4]
    return out


def top_up(chosen: list, cells: dict, period: str, target: dict, budget: float, rng, tol: float = 0.10) -> list:
    chosen = list(chosen)
    names = {w[2] for w in chosen}
    real = defaultdict(float)
    for w in chosen:
        real[w[1]] += w[4]
    total = sum(real.values())
    while total < budget:
        gap_exact, gap_max = budget - total, budget * (1 + tol) - total
        for g in sorted(target, key=lambda g: real[g] - target[g] * budget):
            pool = [w for w in cells.get((period, g), []) if w[2] not in names]
            cand = [w for w in pool if w[4] <= gap_exact] or [w for w in pool if w[4] <= gap_max]
            if cand:
                w = cand[int(rng.integers(len(cand)))]
                chosen.append(w)
                names.add(w[2])
                real[g] += w[4]
                total += w[4]
                break
        else:
            break
    return chosen


def tirer_oeuvres(args) -> list:
    """Tire, pour les jeux A et B et toutes les périodes, des sous-corpus d'œuvres entières disjoints.
    Jeu A : même masse (plus petite période), composition naturelle. Jeu B : même masse et composition
    de genres quasi identique (genres rares écartés, budget x (1 + marge)). Renvoie les lignes de selection_oeuvres.csv."""
    works = load_works(args.manifest, args.workers_comptage)
    periods = [p for p in config.PERIODS if any(w[0] == p for w in works)]
    cells = defaultdict(list)
    for w in works:
        cells[(w[0], w[1])].append(w)
    genres = sorted({w[1] for w in works})
    tok = {(p, g): sum(w[4] for w in cells.get((p, g), [])) for p in periods for g in genres}
    tot_p = {p: sum(tok[(p, g)] for g in genres) for p in periods}
    p_min = min(periods, key=lambda p: tot_p[p])
    main_log.info(f"Plus petite période : {p_min} ({tot_p[p_min] / 1e6:.2f} M tokens d'entraînement)")

    mins = {g: min(tok[(p, g)] for p in periods) for g in genres}
    kept = [g for g in genres if mins[g] >= args.part_rare / 100 * tot_p[p_min]]
    sum_min = sum(mins[g] for g in kept)
    shares_B = {g: mins[g] / sum_min for g in kept}
    budget_B = sum_min * (1 + args.marge)
    budget_A = tot_p[p_min]
    main_log.info(f"Jeu A : budget {budget_A / 1e6:.2f} M tokens par période, composition naturelle")
    main_log.info(f"Jeu B : budget {budget_B / 1e6:.2f} M tokens par période ({len(kept)} genres ; écartés : "
                  f"{', '.join(g for g in genres if g not in kept) or 'aucun'})")
    main_log.info("  parts cibles B : " + ", ".join(f"{g} {100 * s:.1f} %" for g, s in sorted(shares_B.items(), key=lambda x: -x[1])))

    sel_rows = []
    for jeu in ("A", "B"):
        main_log.info(f"\nJEU {jeu} — tirage des sous-corpus disjoints")
        counts = {}
        for pi, p in enumerate(periods):
            budget = min(budget_A, tot_p[p]) if jeu == "A" else budget_B
            shares = ({g: tok[(p, g)] / tot_p[p] for g in genres if tok[(p, g)] > 0} if jeu == "A" else shares_B)
            pool = {(p, g): list(cells.get((p, g), [])) for g in shares}
            counts[p] = 0
            for k in range(1, args.max_sous_corpus + 1):
                rng = np.random.default_rng([args.graine_tirage, 0 if jeu == "A" else 1, pi, k])
                avail = {g: sum(w[4] for w in pool[(p, g)]) for g in shares}
                quota = allocate(shares, budget, avail)
                chosen = []
                for g in quota:
                    chosen += pick_works(pool[(p, g)], quota[g], args.tol_oeuvre, rng)
                chosen = top_up(chosen, pool, p, shares, budget, rng, args.tol_oeuvre)
                n_tok = sum(w[4] for w in chosen)
                real = defaultdict(int)
                for w in chosen:
                    real[w[1]] += w[4]
                dev, worst = (max((abs(real.get(g, 0) / n_tok - shares[g]) * 100, g) for g in shares) if n_tok else (999, ""))
                refus = None
                if k > 1 and n_tok < budget:
                    refus = f"masse insuffisante ({100 * (n_tok / budget - 1):+.1f} % vs cible)"
                elif k > 1 and dev > args.ecart_max:
                    refus = f"composition trop éloignée ({dev:.1f} points, {worst})"
                if not chosen or refus:
                    main_log.info(f"  {p} : sous-corpus {k} impossible — {refus or 'plus d' + chr(39) + 'œuvres disponibles'}")
                    break
                names = {w[2] for w in chosen}
                for g in shares:
                    pool[(p, g)] = [w for w in pool[(p, g)] if w[2] not in names]
                counts[p] += 1
                for w in chosen:
                    sel_rows.append({"jeu": jeu, "sous_corpus": k, "period": p, "macro_genre": w[1],
                                     "filename": w[2], "n_tokens": w[4]})
                main_log.info(f"  {p} : sous-corpus {k} : {len(chosen):>4} œuvres, {n_tok / 1e6:6.2f} M tokens "
                              f"({100 * (n_tok / budget - 1):+.1f} % vs cible) | écart max de composition {dev:4.1f} points ({worst})")
        main_log.info(f"  Jeu {jeu} — sous-corpus par période : " + ", ".join(f"{p} {c}" for p, c in counts.items()))
    return sel_rows


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    global BATCH_SIZE, LEARNING_RATE, EVALS_PER_EPOCH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeux", nargs="+", choices=["A", "B"], default=["A", "B"])
    ap.add_argument("--sous-corpus", type=int, nargs="+", default=None, help="numéros de sous-corpus (défaut : tous)")
    ap.add_argument("--periodes", nargs="+", default=None, choices=config.PERIODS)
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    ap.add_argument("--epochs", type=int, default=None,
                    help="epochs identiques pour tous (défaut : barème de bert1 sur le plus petit corpus du lancement)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--learning-rate", type=float, default=LEARNING_RATE,
                    help="défaut 5e-5 (bert1) ; à augmenter si le batch est agrandi (ex. 1e-4 pour 64)")
    ap.add_argument("--evals-par-epoch", type=int, default=EVALS_PER_EPOCH,
                    help="évaluations par epoch (chacune coûte ~70 s) ; l'arrêt anticipé raisonne en nombre d'évaluations")
    ap.add_argument("--workers", type=int, default=12, help="processus pour l'extraction des TEI")
    ap.add_argument("--prepare-only", action="store_true", help="construit le cache des phrases puis s'arrête")
    ap.add_argument("--gpu", default=None,
                    help="numéro(s) de GPU à utiliser (équivaut à CUDA_VISIBLE_DEVICES) : permet de lancer plusieurs "
                         "processus en parallèle, un par GPU, chacun avec ses --models")
    ap.add_argument("--tag", default=None,
                    help="suffixe des fichiers temporaires et du main.log de ce processus (défaut : noms des modèles "
                         "si --models est un sous-ensemble, sinon aucun)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--yes", action="store_true", help="pas d'attente de 10 s avant suppression")
    ap.add_argument("--manifest", type=Path, default=config.MANIFEST_CSV)
    # tirage des œuvres (phase 0) — mêmes options que step_t1
    ap.add_argument("--retirer", action="store_true",
                    help="refait le tirage des œuvres même si selection_oeuvres.csv existe déjà (sinon il est réutilisé)")
    ap.add_argument("--tirage-seul", action="store_true", help="fait le tirage des œuvres puis s'arrête")
    ap.add_argument("--max-sous-corpus", type=int, default=5, help="sous-corpus disjoints maximum par période")
    ap.add_argument("--ecart-max", type=float, default=5.0, help="écart de composition maximal (points) d'un sous-corpus > 1")
    ap.add_argument("--marge", type=float, default=0.2, help="jeu B : budget = somme des minimums par genre x (1 + marge)")
    ap.add_argument("--part-rare", type=float, default=0.5, help="jeu B : genres écartés si minimum < ce %% de la plus petite période")
    ap.add_argument("--tol-oeuvre", type=float, default=0.10)
    ap.add_argument("--graine-tirage", type=int, default=0)
    ap.add_argument("--workers-comptage", type=int, default=8)
    args = ap.parse_args()
    BATCH_SIZE = args.batch_size
    LEARNING_RATE = args.learning_rate
    EVALS_PER_EPOCH = args.evals_par_epoch

    global main_log, TMP_CORPUS_DIR, HF_DS_CACHE
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)          # avant tout import de torch
    tag = args.tag if args.tag is not None else ("" if set(args.models) == set(MODELS) else "_".join(args.models))
    sfx = f"_{tag}" if tag else ""
    TMP_CORPUS_DIR = OUT_ROOT / f"tmp_corpus{sfx}"
    HF_DS_CACHE = HF_CACHE / f"datasets{sfx}"
    os.environ["HF_DATASETS_CACHE"] = str(HF_DS_CACHE)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    main_log = make_logger("b1", LOG_DIR / f"main{sfx}.log", "w")
    if args.gpu is not None or tag:
        main_log.info(f"Processus « {tag or 'principal'} » | GPU : {os.environ.get('CUDA_VISIBLE_DEVICES', 'tous')}")
    main_log.info("=" * 70 + "\nBERT STEP1 — FINE-TUNING SUR CORPUS ÉQUILIBRÉS\n" + "=" * 70)

    sel_path = OUT_ROOT / "selection_oeuvres.csv"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.retirer or not sel_path.exists():
        main_log.info("Phase 0 — tirage des œuvres (jeux A et B, toutes les périodes)")
        rows = tirer_oeuvres(args)
        tmp_sel = sel_path.with_name(sel_path.name + ".tmp")
        with tmp_sel.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["jeu", "sous_corpus", "period", "macro_genre", "filename", "n_tokens"])
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp_sel, sel_path)
        main_log.info(f"✓ tirage enregistré : {sel_path} ({len(rows):,} lignes)")
        if args.retirer:
            main_log.warning("⚠️  tirage refait : les modèles déjà entraînés correspondent à l'ancien tirage — "
                             "relancer sans --resume pour tout recalculer")
    else:
        main_log.info(f"Phase 0 — tirage existant réutilisé : {sel_path} (--retirer pour le refaire)")
    if args.tirage_seul:
        main_log.info("✓ --tirage-seul : terminé")
        return

    # sélection : (jeu, sous-corpus, période) -> œuvres ; et toutes les œuvres par période (cache)
    combos = defaultdict(set)
    by_period_all = defaultdict(set)
    with sel_path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by_period_all[r["period"]].add(r["filename"])     # cache = toute la sélection, quels que soient les filtres
            if r["jeu"] not in args.jeux:
                continue
            k = int(r["sous_corpus"])
            if (args.sous_corpus and k not in args.sous_corpus) or (args.periodes and r["period"] not in args.periodes):
                continue
            combos[(r["jeu"], k, r["period"])].add(r["filename"])
    order = sorted(combos, key=lambda x: (x[0], x[1], config.PERIODS.index(x[2])))
    n_total = len(order) * len(args.models)
    main_log.info(f"jeux {args.jeux} | {len(order)} combinaisons (jeu, sous-corpus, période) x "
                  f"{len(args.models)} modèles = {n_total} fine-tunings")
    main_log.info(f"Mode : {'REPRISE' if args.resume else 'À NEUF (sorties précédentes supprimées)'}")
    if not order:
        sys.exit("Aucune combinaison dans la sélection pour ces options.")

    if not tag:                       # en parallèle, on ne touche pas aux fichiers temporaires des autres processus
        for f in OUT_ROOT.rglob("*.tmp"):
            if f.is_file():
                f.unlink()
    shutil.rmtree(HF_DS_CACHE, ignore_errors=True)
    shutil.rmtree(TMP_CORPUS_DIR, ignore_errors=True)

    # Phase 1 — cache des phrases
    main_log.info("Phase 1 — phrases des œuvres sélectionnées (TEI sources, casse et ponctuation conservées)")
    periodes_utiles = {p for (_, _, p) in order}
    cache_paths = {p: build_period_cache(p, sorted(by_period_all[p]), args.workers) for p in periodes_utiles}
    if args.prepare_only:
        main_log.info("✓ --prepare-only : terminé")
        return

    # Phase 2 — taille des corpus et nombre d'epochs commun
    main_log.info("Phase 2 — taille des corpus d'entraînement")
    sizes = {}
    for key in order:
        jeu, k, p = key
        tmp = TMP_CORPUS_DIR / f"{jeu}_s{k}_{p}.txt"
        n_lines, n_words, n_works = write_combo_corpus(cache_paths[p], combos[key], tmp)
        sizes[key] = {"n_lines": n_lines, "n_words": n_words, "n_works": n_works, "path": tmp}
        miss = len(combos[key]) - n_works
        main_log.info(f"  {jeu}/s{k}/{p} : {n_works} œuvres" + (f" ({miss} sans texte)" if miss else "") +
                      f", {n_lines:,} phrases, ~{n_words / 1e6:.1f} M mots")
    epochs = args.epochs or get_adaptive_epochs(min(s["n_lines"] for s in sizes.values()))
    main_log.info(f"Epochs communs à tous les fine-tunings de ce lancement : {epochs}"
                  f"{' (imposé)' if args.epochs else ' (barème bert1, plus petit corpus)'}")

    if not args.resume:
        existing = [(j, k, m, p) for (j, k, p) in order for m in args.models if combo_dir(j, k, m, p).exists()]
        if existing:
            main_log.warning(f"⚠️  {len(existing)} entraînements existants vont être SUPPRIMÉS "
                             f"(--resume pour les conserver)")
            if not args.yes:
                for s in range(10, 0, -1):
                    print(f"   suppression dans {s} s (Ctrl+C pour annuler)...", end="\r", flush=True)
                    time.sleep(1)
                print(" " * 60)
            for j, k, m, p in existing:
                clean_previous_run(j, k, m, p)

    # Phase 3 — fine-tuning (un corpus, puis les modèles demandés)
    main_log.info("Phase 3 — fine-tuning")
    done, durations, failed = 0, [], []
    for key in order:
        jeu, k, p = key
        sz = sizes[key]
        for model_name in args.models:
            done += 1
            t0 = time.time()
            try:
                sz["rang"] = f"{done}/{n_total}"
                trained = train_one(jeu, k, model_name, MODELS[model_name], p, sz["path"], epochs,
                                    args.resume, sz)
            except Exception as e:
                main_log.error(f"❌ Échec {jeu}/s{k}/{model_name}/{p} : {e}", exc_info=True)
                failed.append(f"{jeu}/s{k}/{model_name}/{p}")
                continue
            if trained:
                durations.append(time.time() - t0)
                eta = sum(durations) / len(durations) * (n_total - done)
                main_log.info(f"Avancement {done}/{n_total} | dernier : {durations[-1] / 60:.1f} min | "
                              f"reste ≈ {eta / 60:.0f} min")
        sz["path"].unlink(missing_ok=True)

    shutil.rmtree(TMP_CORPUS_DIR, ignore_errors=True)
    main_log.info("=" * 70)
    if failed:
        main_log.error(f"❌ {len(failed)} échec(s) : {', '.join(failed)} — relancer avec --resume")
    main_log.info(f"{'⚠️ TERMINÉ AVEC ÉCHECS' if failed else '✓ FINE-TUNING TERMINÉ'} — résumé : {SUMMARY_CSV}")
    main_log.info("=" * 70)


if __name__ == "__main__":
    main()