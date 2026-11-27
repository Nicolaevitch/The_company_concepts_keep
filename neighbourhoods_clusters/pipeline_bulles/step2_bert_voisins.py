"""
BERT — ÉTAPE 2 : PROTOTYPES DES MOTS ÉTUDIÉS ET PLUS PROCHES VOISINS
======================================================================
Pour chaque modèle fine-tuné (modèle × jeu × sous-corpus × période), calcule
un PROTOTYPE par mot étudié (moyenne de ses vecteurs contextuels), corrige
l'anisotropie de l'espace, puis cherche les K plus proches voisins. Les
voisins sont écrits AU MÊME FORMAT que le diagnostic Word2Vec
(graphe_voisins/mots_etudies/) : step_h1 (entourage des pôles) s'applique
tel quel, avec --diag-dir.

1. OCCURRENCES — dans les phrases des œuvres du sous-corpus (exactement
   celles vues au fine-tuning : cache_segments/<période>.jsonl filtré par
   selection_oeuvres.csv), on relève les occurrences de chaque mot étudié,
   sans tenir compte de la casse. Un mot central rassemble les occurrences
   de toutes ses formes (colonne words_ok de lemma_variants.csv : roi, rois,
   roy) ; la colonne lefff_forms (roi / reine) n'est JAMAIS utilisée. Au plus
   --max-occ occurrences par mot (tirage au hasard reproductible).

2. NORMALISATION DU MOT CIBLE (Laicher et al. 2021) — dans chaque phrase,
   l'occurrence est remplacée par la forme du mot étudié en minuscules
   (« Roy » -> « roi ») ; le reste de la phrase est inchangé. Un mot est
   ainsi toujours découpé en sous-mots de la même façon, quelles que soient
   la graphie et la période. --sans-normalisation-cible pour désactiver.

3. PROTOTYPE — vecteur de l'occurrence = moyenne de ses sous-mots, sur la
   moyenne des couches --layers (par défaut les 4 dernières, comme l'article ;
   ce sont aussi les couches fine-tunées). Prototype = moyenne des occurrences.
   Phrase coupée à ± --window-chars caractères autour du mot.

4. CORRECTION DE L'ANISOTROPIE (Mu & Viswanath 2018), espace par espace :
   centrage (moins le vecteur moyen), retrait des --n-pc premières
   composantes principales, normalisation. Mesures : similarité moyenne
   entre mots tirés au hasard (avant / après), variance retirée.

5. CONTRÔLE DE L'EFFET DE FORME — part des voisins qui ont le même nombre
   de sous-mots que le mot cible, comparée à la part attendue au hasard,
   avant et après correction.

Mots retenus : les mots étudiés avec au moins --min-occ occurrences dans
CHACUNE des 10 périodes du (modèle, jeu, sous-corpus) ; les voisins sont
cherchés parmi eux seuls.

Entrées : corpus/modele_bert_finetune/ (modèles, selection_oeuvres.csv,
          cache_segments/), corpus/studied_word/studied_words.txt,
          lemma_variants.csv (ancien projet, lecture seule).
Sorties : corpus/graphe_voisins_bert/<modèle>/<jeu>_s<k>/
    prototypes/<période>.npz   prototypes bruts (reprise : non recalculés)
    common_words.txt           mots retenus (ordre = index des voisins)
    knn_<période>.npz          voisins après correction (idx, sims), K = --k
    isotropie.csv              une ligne par période : anisotropie et effet de forme
    couverture.csv             occurrences par mot et par période
  corpus/graphe_voisins_bert/logs/step2<tag>.log   journal

Usage (depuis /data/corpora/mdejurquet/cluster_devolution) :
    python3 pipeline_2/step2_bert_voisins.py                       # jeu B, s1 et s2
    python3 pipeline_2/step2_bert_voisins.py --jeux B --sous-corpus 1 --models camembert-base
    python3 pipeline_2/step2_bert_voisins.py --gpu 1 --models dalembert --tag dal
  puis :
    python3 pipeline_principale/step_h1_central_hubs.py \\
        --diag-dir corpus/graphe_voisins_bert/camembert-base/B_s1 \\
        --out-dir corpus/methode_entourage_direct/bert_camembert-base_B_s1_k20
"""

import argparse
import csv
import gc
import json
import logging
import os
import re
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins

# ==============================================================================
# CONFIG
# ==============================================================================

PERIODS = list(chemins.PERIODS)
MODELS_DEFAULT = ["camembert-base", "dalembert"]
JEUX_DEFAULT = ["B"]
SOUS_CORPUS_DEFAULT = [1, 2]
LAYERS_DEFAULT = [-4, -3, -2, -1]
MAX_OCC_DEFAULT = 100
MIN_OCC_DEFAULT = 20
WINDOW_CHARS_DEFAULT = 200
MAX_LENGTH_DEFAULT = 160
BATCH_DEFAULT = 128
K_DEFAULT = 50
N_PC_DEFAULT = 7
SEED = 42
N_PAIRES_ISOTROPIE = 5000
K_FORME = 20

WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")

log = logging.getLogger("b2")


def setup_logging(path: Path, name="b2", console=True) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    fh = logging.FileHandler(path, encoding="utf-8", mode="w")   # journal du dernier lancement seulement
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ==============================================================================
# MOTS ET FORMES
# ==============================================================================

def load_studied() -> list:
    with chemins.STUDIED_WORDS.open(encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def build_form_map(studied: list):
    """forme en minuscules -> mot étudié. Un mot étudié garde toujours sa propre
    forme ; un lemme central reçoit en plus ses formes words_ok."""
    form_to_word = {w.lower(): w for w in studied}
    studied_set = set(studied)
    centrals = set()
    if chemins.LEMMA_VARIANTS.exists():
        with chemins.LEMMA_VARIANTS.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                lemma = (row.get("lemma") or "").strip().lower()
                if lemma not in studied_set:
                    continue
                centrals.add(lemma)
                for form in re.split(r"[\s|;]+", row.get("words_ok") or ""):
                    form = form.strip().lower()
                    if form and form not in form_to_word:
                        form_to_word[form] = lemma
    else:
        log.warning(f"{chemins.LEMMA_VARIANTS} introuvable : pas de regroupement des formes")
    n_extra = sum(1 for f, w in form_to_word.items() if f != w.lower())
    log.info(f"Mots étudiés : {len(studied):,} | lemmes centraux : {len(centrals):,} | "
             f"formes supplémentaires rattachées : {n_extra:,}")
    return form_to_word, centrals


# ==============================================================================
# OCCURRENCES
# ==============================================================================

def load_selection() -> dict:
    sel = defaultdict(set)
    with chemins.BERT_SELECTION.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sel[(r["jeu"], int(r["sous_corpus"]), r["period"])].add(r["filename"])
    return sel


def snippet(sent: str, a: int, b: int, target: str, window: int):
    lo, hi = max(0, a - window), min(len(sent), b + window)
    if lo > 0:
        sp = sent.find(" ", lo, a)
        lo = sp + 1 if sp != -1 else lo
    if hi < len(sent):
        sp = sent.rfind(" ", b, hi)
        hi = sp if sp != -1 else hi
    text = sent[lo:a] + target + sent[b:hi]
    return text, a - lo, a - lo + len(target)


def extract_occurrences(period: str, works: set, form_to_word: dict, max_occ: int,
                        window: int, normaliser: bool):
    """Tirage reproductible (réservoir) d'au plus max_occ occurrences par mot."""
    cache = chemins.BERT_CACHE_SEGMENTS / f"{period}.jsonl"
    reservoir = defaultdict(list)
    seen = defaultdict(int)
    rng = np.random.default_rng([SEED, zlib.crc32(period.encode())])
    n_works = n_sent = 0
    with cache.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["f"] not in works:
                continue
            n_works += 1
            for sent in d["s"]:
                n_sent += 1
                for m in WORD_RE.finditer(sent):
                    w = form_to_word.get(m.group(0).lower())
                    if w is None:
                        continue
                    target = w.lower() if normaliser else m.group(0)
                    n = seen[w]
                    seen[w] = n + 1
                    if n < max_occ:
                        reservoir[w].append(snippet(sent, m.start(), m.end(), target, window))
                    else:
                        j = int(rng.integers(0, n + 1))
                        if j < max_occ:
                            reservoir[w][j] = snippet(sent, m.start(), m.end(), target, window)
    return reservoir, seen, n_works, n_sent


# ==============================================================================
# PROTOTYPES
# ==============================================================================

def compute_prototypes(model_dir: Path, words: list, reservoir: dict, layers: list,
                       batch_size: int, max_length: int):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    fast = tok.is_fast
    if not fast:
        # tokenizer « lent » (FlauBERT) : pas de positions des sous-mots ; on découpe séparément le
        # texte avant le mot, le mot et le texte après, pour savoir quels sous-mots sont le mot
        log.info(f"    tokenizer lent ({type(tok).__name__}) : sous-mots du mot repérés par découpage en trois")
        def with_special(ids):
            try:
                return tok.build_inputs_with_special_tokens(ids)
            except AttributeError:                       # versions récentes : jetons de début et de fin à la main
                a = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
                b = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
                return ([a] if a is not None else []) + list(ids) + ([b] if b is not None else [])
        lead = with_special([-7]).index(-7)                                  # jetons spéciaux en tête
        n_special = len(with_special([]))
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    def encode_slow(batch):
        rows, targets = [], []
        for _, text, s, e in batch:
            left, mid, right = (tok.convert_tokens_to_ids(tok.tokenize(x)) if x.strip() else []
                                for x in (text[:s], text[s:e], text[e:]))
            room = max_length - n_special - len(mid)
            if room < 0:                                   # mot plus long que la fenêtre : on le tronque
                mid, room = mid[:max_length - n_special], 0
            keep_l = min(len(left), max(room // 2, room - len(right)))
            keep_r = min(len(right), room - keep_l)
            ids = left[len(left) - keep_l:] + mid + right[:keep_r]
            rows.append(with_special(ids))
            targets.append((lead + keep_l, lead + keep_l + len(mid)))
        L = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        tmask = torch.zeros((len(rows), L), dtype=torch.bool)
        for i, (r, (a, b)) in enumerate(zip(rows, targets)):
            input_ids[i, :len(r)] = torch.tensor(r)
            att[i, :len(r)] = 1
            tmask[i, a:b] = True
        return {"input_ids": input_ids, "attention_mask": att}, tmask
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(str(model_dir)).to(device).eval()
    hidden = model.config.hidden_size

    flat = [(wi, *occ) for wi, w in enumerate(words) for occ in reservoir.get(w, [])]
    flat.sort(key=lambda x: len(x[1]))                     # lots de longueurs voisines
    sums = np.zeros((len(words), hidden), dtype=np.float64)
    used = np.zeros(len(words), dtype=np.int64)
    lost = 0
    t0 = time.time()
    for start in range(0, len(flat), batch_size):
        batch = flat[start:start + batch_size]
        if fast:
            enc = tok([b[1] for b in batch], return_offsets_mapping=True, truncation=True,
                      max_length=max_length, padding=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping")
        else:
            enc, tmask = encode_slow(batch)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
        hs = torch.stack([out.hidden_states[l] for l in layers]).float().mean(0)
        if fast:
            s = torch.tensor([b[2] for b in batch]).unsqueeze(1)
            e = torch.tensor([b[3] for b in batch]).unsqueeze(1)
            st, en = offsets[..., 0], offsets[..., 1]
            mask = (st < e) & (en > s) & (en > st)
        else:
            mask = tmask
        n_tok = mask.sum(1)
        mask = mask.to(device).unsqueeze(-1).float()
        vecs = ((hs * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
        ok = (n_tok > 0).numpy()
        lost += int((~ok).sum())
        idx = np.array([b[0] for b in batch])[ok]
        np.add.at(sums, idx, vecs[ok])
        np.add.at(used, idx, 1)
        if (start // batch_size) % 500 == 0 and start:
            rate = start / (time.time() - t0)
            log.info(f"      {start:,}/{len(flat):,} occurrences ({rate:.0f}/s, "
                     f"reste ~{(len(flat) - start) / rate / 60:.0f} min)")
    protos = np.where(used[:, None] > 0, sums / np.maximum(used, 1)[:, None], 0)
    n_pieces = np.array([len(tok(" " + w, add_special_tokens=False)["input_ids"]) for w in words])
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return protos.astype(np.float32), used, lost, n_pieces, time.time() - t0


# ==============================================================================
# ANISOTROPIE, VOISINS, CONTRÔLES
# ==============================================================================

def normalize_rows(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def correct_anisotropy(X, n_pc: int):
    Xc = X - X.mean(axis=0, keepdims=True)
    if n_pc > 0:
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var_removed = float((S[:n_pc] ** 2).sum() / (S ** 2).sum())
        top = Vt[:n_pc]
        Xc = Xc - (Xc @ top.T) @ top
    else:
        var_removed = 0.0
    return normalize_rows(Xc), var_removed


def mean_random_cosine(Xn, rng, n_pairs=N_PAIRES_ISOTROPIE):
    n = len(Xn)
    a, b = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    keep = a != b
    return float((Xn[a[keep]] * Xn[b[keep]]).sum(1).mean())


def knn(Xn, k: int, block: int = 2000):
    n = len(Xn)
    idx = np.empty((n, k), dtype=np.int32)
    sims = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, block):
        end = min(start + block, n)
        S = Xn[start:end] @ Xn.T
        S[np.arange(end - start), np.arange(start, end)] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        idx[start:end] = part
        sims[start:end] = np.take_along_axis(S, part, axis=1)
    return idx, sims


def same_pieces_rate(idx, n_pieces, k=K_FORME):
    order_top = idx[:, :k]
    same = (n_pieces[order_top] == n_pieces[:, None]).mean()
    _, counts = np.unique(n_pieces, return_counts=True)
    expected = float(((counts / counts.sum()) ** 2).sum())
    return float(same), expected


def sort_knn(idx, sims):
    order = np.argsort(-sims, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(sims, order, axis=1)


# ==============================================================================
# FINALISATION D'UN (MODÈLE, JEU, SOUS-CORPUS)
# ==============================================================================

def parametres_prototypes(args) -> dict:
    """Ce qui fait qu'un prototype est comparable à un autre : enregistré dans chaque fichier."""
    return {"max_occ": int(args.max_occ), "couches": ",".join(map(str, args.layers)),
            "fenetre": int(args.window_chars), "max_length": int(args.max_length),
            "normalisation_cible": int(not args.sans_normalisation_cible)}


def prototypes_compatibles(f: Path, args) -> tuple:
    """(oui/non, raison). Les fichiers d'avant l'enregistrement des paramètres n'ont que `used` :
    on y reconnaît max_occ (les mots fréquents atteignent exactement le maximum)."""
    try:
        z = np.load(f, allow_pickle=False)
    except Exception as e:  # fichier coupé par un arrêt
        return False, f"illisible ({e.__class__.__name__})"
    voulu = parametres_prototypes(args)
    if "parametres" in z.files:
        eu = json.loads(str(z["parametres"]))
        diff = [f"{c} {eu.get(c)} au lieu de {v}" for c, v in voulu.items() if eu.get(c) != v]
        return (not diff), ", ".join(diff)
    m = int(z["used"].max())
    return (m == args.max_occ), ("" if m == args.max_occ else f"max_occ {m} au lieu de {args.max_occ}")


def effacer_voisins(out_dir: Path):
    """Les voisins d'une version précédente, effacés avant d'écrire les nouveaux."""
    for f in list(out_dir.glob("knn_*.npz")) + [out_dir / n for n in ("common_words.txt", "couverture.csv", "isotropie.csv")]:
        if f.exists():
            f.unlink()


def finalize(out_dir: Path, studied: list, centrals: set, args):
    effacer_voisins(out_dir)
    protos = {}
    for p in PERIODS:
        f = out_dir / "prototypes" / f"{p}.npz"
        if not f.exists():
            log.info(f"  {out_dir.name} : prototypes manquants pour {p}, voisins non calculés")
            return
        ok, raison = prototypes_compatibles(f, args)
        if not ok:
            log.warning(f"  {out_dir.parent.name}/{out_dir.name}/{p} : prototypes faits avec d'autres paramètres "
                        f"({raison}) — relancer sans --voisins-seuls pour les recalculer ; voisins non calculés")
            return
        protos[p] = np.load(f, allow_pickle=False)
    used = np.stack([protos[p]["used"] for p in PERIODS])           # périodes × mots
    seen = np.stack([protos[p]["seen"] for p in PERIODS])
    common = np.where((used >= args.min_occ).all(axis=0))[0]
    words = [studied[i] for i in common]
    lost_central = sorted(w for i, w in enumerate(studied)
                          if w in centrals and not (used[:, i] >= args.min_occ).all())
    log.info(f"  {out_dir.parent.name}/{out_dir.name} : {len(words):,}/{len(studied):,} mots avec "
             f">= {args.min_occ} occurrences dans les 10 périodes ; lemmes centraux perdus : "
             f"{len(lost_central):,}" + (f" (ex. : {', '.join(lost_central[:12])})" if lost_central else ""))
    if len(words) <= args.k + 1:
        log.warning("  trop peu de mots pour chercher des voisins")
        return

    with (out_dir / "common_words.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
    common_set = set(common.tolist())
    with (out_dir / "couverture.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "central", "retenu"] + [f"occ_{p}" for p in PERIODS])
        for i, word in enumerate(studied):
            w.writerow([word, int(word in centrals), int(i in common_set)] + seen[:, i].tolist())

    rng = np.random.default_rng(SEED)
    iso_rows, mats = [], []
    import scipy.sparse as sp
    for p in PERIODS:
        X = protos[p]["vecs"].astype(np.float32)[common]
        n_pieces = protos[p]["n_pieces"][common]
        Xn_raw = normalize_rows(X)
        cos_raw = mean_random_cosine(Xn_raw, rng)
        idx_raw, _ = knn(Xn_raw, K_FORME)
        same_raw, expected = same_pieces_rate(idx_raw, n_pieces)
        Xn, var_removed = correct_anisotropy(X, args.n_pc)
        cos_cor = mean_random_cosine(Xn, rng)
        idx, sims = sort_knn(*knn(Xn, args.k))
        same_cor, _ = same_pieces_rate(idx, n_pieces)
        np.savez_compressed(out_dir / f"knn_{p}.npz", idx=idx, sims=sims)
        top = idx[:, :20]
        n = len(words)
        mats.append(sp.csr_matrix((np.ones(top.size, dtype=np.int8),
                                   (np.repeat(np.arange(n), 20), top.ravel())), shape=(n, n)))
        iso_rows.append({"period": p, "n_words": n, "cos_moyen_avant": round(cos_raw, 4),
                         "cos_moyen_apres": round(cos_cor, 4),
                         "variance_retiree": round(var_removed, 4),
                         "meme_nb_sous_mots_avant": round(same_raw, 4),
                         "meme_nb_sous_mots_apres": round(same_cor, 4),
                         "meme_nb_sous_mots_hasard": round(expected, 4)})
    for t in range(1, len(PERIODS)):
        o = np.asarray(mats[t].multiply(mats[t - 1]).sum(axis=1)).ravel()
        iso_rows[t]["jaccard20_avec_prec"] = round(float((o / (40 - o)).mean()), 4)
    iso_rows[0]["jaccard20_avec_prec"] = ""
    with (out_dir / "isotropie.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(iso_rows[-1].keys()))
        wr.writeheader()
        wr.writerows(iso_rows)

    log.info(f"    {'période':<11}{'cos avant':>10}{'après':>8}{'var. ret.':>10}"
             f"{'forme avant':>12}{'après':>8}{'hasard':>8}{'J20 préc.':>10}")
    for r in iso_rows:
        log.info(f"    {r['period']:<11}{r['cos_moyen_avant']:>10}{r['cos_moyen_apres']:>8}"
                 f"{r['variance_retiree']:>10}{r['meme_nb_sous_mots_avant']:>12}"
                 f"{r['meme_nb_sous_mots_apres']:>8}{r['meme_nb_sous_mots_hasard']:>8}"
                 f"{str(r['jaccard20_avec_prec']):>10}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeux", nargs="+", default=JEUX_DEFAULT)
    ap.add_argument("--sous-corpus", type=int, nargs="+", default=SOUS_CORPUS_DEFAULT)
    ap.add_argument("--models", nargs="+", default=MODELS_DEFAULT)
    ap.add_argument("--layers", type=int, nargs="+", default=LAYERS_DEFAULT)
    ap.add_argument("--max-occ", type=int, default=MAX_OCC_DEFAULT)
    ap.add_argument("--min-occ", type=int, default=MIN_OCC_DEFAULT)
    ap.add_argument("--window-chars", type=int, default=WINDOW_CHARS_DEFAULT)
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=BATCH_DEFAULT)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--n-pc", type=int, default=N_PC_DEFAULT,
                    help="composantes principales retirées (0 = centrage seul)")
    ap.add_argument("--sans-normalisation-cible", action="store_true")
    ap.add_argument("--gpu", default=None, help="numéro de GPU (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--tag", default="", help="suffixe du journal global (lancements parallèles)")
    ap.add_argument("--recalculer", action="store_true",
                    help="recalcule les prototypes même s'ils existent")
    ap.add_argument("--voisins-seuls", action="store_true",
                    help="ne recalcule que l'étape 4-5 (voisins) à partir des prototypes")
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    root = chemins.verifier_ecriture(chemins.GRAPHE_BERT_DIR)
    global log
    log = setup_logging(root / "logs" / f"step2{('_' + args.tag) if args.tag else ''}.log")
    log.info("=" * 70)
    log.info("BERT — PROTOTYPES ET VOISINS DES MOTS ÉTUDIÉS")
    log.info("=" * 70)
    log.info(f"jeux {args.jeux} | sous-corpus {args.sous_corpus} | modèles {args.models}")
    log.info(f"couches {args.layers} | max {args.max_occ} occ./mot | min {args.min_occ} | "
             f"fenêtre ±{args.window_chars} car. | {args.n_pc} composantes retirées | K = {args.k} | "
             f"normalisation du mot cible : {'non' if args.sans_normalisation_cible else 'oui'}")
    t_all = time.time()

    studied = load_studied()
    form_to_word, centrals = build_form_map(studied)
    selection = load_selection()

    for jeu in args.jeux:
        for k in args.sous_corpus:
            out_dirs = {m: chemins.verifier_ecriture(chemins.GRAPHE_BERT_DIR / m / f"{jeu}_s{k}")
                        for m in args.models}
            if not args.voisins_seuls:
                for p in PERIODS:
                    works = selection.get((jeu, k, p))
                    todo = []
                    for m in args.models:
                        mdir = chemins.BERT_FINETUNE_DIR / jeu / f"s{k}" / m / p
                        out = out_dirs[m] / "prototypes" / f"{p}.npz"
                        if not ((mdir / "model.safetensors").exists()
                                or (mdir / "pytorch_model.bin").exists()):
                            log.info(f"  {m}/{jeu}_s{k}/{p} : modèle fine-tuné absent, ignoré")
                        elif out.exists() and not args.recalculer and prototypes_compatibles(out, args)[0]:
                            log.info(f"  {m}/{jeu}_s{k}/{p} : prototypes déjà calculés (mêmes paramètres)")
                        else:
                            if out.exists() and not args.recalculer:
                                log.info(f"  {m}/{jeu}_s{k}/{p} : prototypes à refaire "
                                         f"({prototypes_compatibles(out, args)[1]})")
                            todo.append((m, mdir, out))
                    if not todo:
                        continue
                    if not works:
                        log.warning(f"  {jeu}_s{k}/{p} : aucune œuvre dans la sélection, ignoré")
                        continue
                    t = time.time()
                    reservoir, seen, n_works, n_sent = extract_occurrences(
                        p, works, form_to_word, args.max_occ, args.window_chars,
                        not args.sans_normalisation_cible)
                    n_occ = sum(len(v) for v in reservoir.values())
                    log.info(f"\n{jeu}_s{k}/{p} : {n_works:,} œuvres, {n_sent:,} phrases, "
                             f"{n_occ:,} occurrences retenues pour {len(reservoir):,} mots "
                             f"[{time.time() - t:.0f}s]")
                    seen_arr = np.array([seen.get(w, 0) for w in studied])
                    for m, mdir, out in todo:
                        protos, used, lost, n_pieces, secs = compute_prototypes(
                            mdir, studied, reservoir, args.layers, args.batch_size, args.max_length)
                        out.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(out, vecs=protos.astype(np.float16), used=used,
                                            seen=seen_arr, n_pieces=n_pieces,
                                            parametres=json.dumps(parametres_prototypes(args)))
                        log.info(f"    {m} : {int((used > 0).sum()):,} mots, {secs / 60:.1f} min"
                                 + (f" ({lost:,} occurrences perdues : mot coupé par la longueur "
                                    f"maximale)" if lost else ""))
                    del reservoir
                    gc.collect()
            log.info(f"\nVoisins pour le jeu {jeu}, sous-corpus {k} :")
            for m in args.models:
                finalize(out_dirs[m], studied, centrals, args)

    log.info(f"\n✓ TERMINÉ en {(time.time() - t_all) / 60:.1f} min — sorties dans {root}")


if __name__ == "__main__":
    main()