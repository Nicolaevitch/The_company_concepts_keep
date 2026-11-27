"""
ENTRAÎNEMENT ÉQUILIBRÉ — ÉTAPE T1 : TIRAGE D'ŒUVRES ET ENTRAÎNEMENT DES MODÈLES
======================================================================
Réentraîne les 10 modèles Word2Vec de période sur des échantillons d'ŒUVRES
ENTIÈRES, pour neutraliser deux différences entre périodes :

  Jeu A — même MASSE de tokens dans toutes les périodes.
      Budget = taille de la plus petite période (1700-1710, tout est gardé).
      Dans chaque période, le tirage est stratifié par genre au prorata de la
      composition naturelle de la période : la composition reste celle de
      l'époque, seule la taille change.

  Jeu B — même masse ET composition de genres (presque) identique.
      Seuls les genres présents en quantité suffisante dans TOUTES les périodes
      sont gardés (règle de T0 : minimum du genre sur les périodes >= --part-rare
      % de la plus petite période). Parts cibles = minimum de chaque genre sur
      les périodes (le maximum possible pour une composition strictement
      identique), budget multiplié par (1 + --marge). Quand une période n'a pas
      assez d'un genre, elle prend tout ce qu'elle a et le reste est réparti sur
      les autres genres au prorata : la composition s'écarte alors un peu de la
      cible (écarts affichés dans le journal).

Les œuvres sont prises entières. Tolérance --tol-oeuvre (10 %) : le quota d'un genre peut être
manqué ou dépassé de 10 % ; la masse d'une période, elle, n'est tolérée qu'au-dessus du
budget (jamais en dessous, au plus +10 %) : une passe de complément ajoute des œuvres
jusqu'à atteindre le budget, en visant l'écart le plus faible possible
et concaténées dans un ordre aléatoire ; le texte passe ensuite par exactement
le même traitement que step3_free_training.py (corpus_common : tokenisation,
élisions, lemmatisation ciblée, blocs de 60 tokens) et les MÊMES réglages
Word2Vec (CBOW, 300 d, fenêtre 8, min_count 50, 10 epochs, negative 10, graine 1).

SOUS-CORPUS MULTIPLES. Quand une période est assez fournie, elle donne plusieurs sous-corpus
DISJOINTS (aucune œuvre en commun) : le sous-corpus 1 est tiré, ses œuvres sont retirées du
stock, le sous-corpus 2 est tiré dans ce qui reste, etc. (au plus --sous-corpus par période).
Un sous-corpus supplémentaire n'est accepté que s'il atteint le budget de masse ET si sa
composition reste à moins de --ecart-max points de la cible. Une période peu fournie
(1700-1710 pour le jeu A) n'en donne qu'un. On obtient ainsi plusieurs modèles pour une même
période, entraînés sur des textes différents avec les mêmes réglages et la même graine :
leurs différences mesurent le bruit dû au choix des œuvres.

Entrées (config.py du pipeline principal) : corpus/manifest.csv et œuvres de
corpus/by_work/. Aucun fichier de l'ancien projet n'est modifié.

Sorties dans <out-dir> (par défaut corpus_pipeline2/modeles_equilibres, à la racine du projet) :
    <jeu>/s<k>/model_free_<période>.bin    modèles du sous-corpus k (Word2Vec.save, même nom
                                           que les modèles libres : utilisables avec
                                           step_c1 --models-dir <jeu>/s<k>). s1 existe pour
                                           toutes les périodes ; s2, s3... seulement pour
                                           les périodes assez fournies.
    <jeu>/s<k>/shared_vocabulary_free.txt  mots communs aux 10 périodes (seulement si les
                                           10 périodes ont un sous-corpus k)
    selection_oeuvres.csv                  œuvres tirées (jeu, sous-corpus, période,
                                           genre, fichier, nombre de tokens)
    entrainement_equilibre.log
À chaque lancement, les sorties des jeux demandés sont supprimées puis recalculées ; l'autre
jeu est laissé intact. Le journal et selection_oeuvres.csv sont réécrits en entier : lancer
les deux jeux en une fois, ou utiliser --sans-entrainement pour vérifier d'abord le tirage
(rapide, aucun modèle).

Usage :
    python3 pipeline_2/step_t1_sample_and_train.py --sans-entrainement          # tirage seul
    python3 pipeline_2/step_t1_sample_and_train.py --jeux A B                     # tout
    python3 pipeline_2/step_t1_sample_and_train.py --jeux B --sous-corpus 1 --periodes 1700-1710
"""

import argparse
import csv
import logging
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from step_t0_budget_tokens_genre import count_tokens, work_path, PIPELINE2_OUT, config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_common import _tokenize, chunk_tokens, CHUNK_SIZE      # mêmes fonctions que step3

OUT_DIR_DEFAULT = PIPELINE2_OUT / "modeles_equilibres"

# Mêmes réglages que step3_free_training.py (CONFIG["w2v"]), graine 1 = défaut de gensim
W2V = {"vector_size": 300, "window": 8, "min_count": 50, "workers": 4,
       "sg": 0, "epochs": 10, "negative": 10, "seed": 1}

log = logging.getLogger("t1")


def setup_logging(path: Path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)


# ==============================================================================
# DONNÉES
# ==============================================================================

def load_works(manifest: Path, workers: int):
    """Liste des œuvres [(période, genre, nom_fichier, chemin, n_tokens)] avec leur taille en tokens d'entraînement."""
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["period"] in config.PERIODS]
    paths = [work_path(r) for r in rows]
    log.info(f"{len(rows):,} œuvres dans {manifest} — comptage des tokens ({workers} processus)...")
    with Pool(workers) as pool:
        counts = pool.map(count_tokens, paths, chunksize=20)
    works, bad = [], 0
    for r, p, c in zip(rows, paths, counts):
        if c <= 0:
            bad += 1
            continue
        works.append((r["period"], r["macro_genre"], r["filename"], p, c))
    if bad:
        log.warning(f"  {bad:,} œuvres vides ou illisibles ignorées")
    return works


# ==============================================================================
# QUOTAS
# ==============================================================================

def allocate(shares: dict, budget: float, avail: dict) -> dict:
    """Quota par genre : part * budget, plafonné par ce que la période a de ce genre ;
    le manque est reparti sur les genres non plafonnés, au prorata des parts."""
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
    """Œuvres entières tirées au hasard dans une cellule (période, genre) jusqu'à ~quota tokens."""
    if quota >= 0.999 * sum(w[4] for w in cell):     # quota >= disponible : on prend tout
        return list(cell)
    order = rng.permutation(len(cell))
    out, cum = [], 0
    for i in order:
        if cum >= quota * (1 - tol):           # quota d'un genre : tolérance de part et d'autre (±tol) ; c'est la passe
            break                              # de complément (top_up) qui garantit ensuite le budget de la période
        if cum + cell[i][4] <= quota * (1 + tol):
            out.append(cell[i])
            cum += cell[i][4]
    return out


def top_up(chosen: list, cells: dict, period: str, target: dict, budget: float, rng, tol: float = 0.10) -> list:
    """Complète une période restée sous le budget (ex. œuvres trop grosses pour un quota) : ajoute des
    œuvres entières, dans les genres les plus en dessous de leur part cible, jusqu'à atteindre le budget.
    Tolérance à sens unique : jamais sous le budget, au plus `tol` au-dessus. On préfère une œuvre qui
    tient dans l'écart restant ; à défaut, la plus petite qui dépasse sans franchir `tol`."""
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


# ==============================================================================
# ENTRAÎNEMENT
# ==============================================================================

def train_period(selected: list, rng, out_path: Path, workers: int):
    from gensim.models import Word2Vec
    order = rng.permutation(len(selected))
    tokens = []
    for i in order:
        text = Path(selected[i][3]).read_text(encoding="utf-8", errors="ignore")
        tokens.extend(_tokenize(text, True))
    sentences = chunk_tokens(tokens)
    t0 = time.time()
    params = dict(W2V, workers=workers)
    model = Word2Vec(sentences=sentences, compute_loss=True, **params)
    model.save(str(out_path))
    return len(tokens), len(sentences), len(model.wv), (time.time() - t0) / 60, set(model.wv.key_to_index)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeux", nargs="+", choices=["A", "B"], default=["A", "B"])
    ap.add_argument("--sous-corpus", type=int, default=5,
                    help="nombre maximal de sous-corpus disjoints par période (selon ce que la période permet)")
    ap.add_argument("--ecart-max", type=float, default=5.0,
                    help="un sous-corpus supplémentaire est refusé si sa composition s'écarte de la cible de plus de "
                         "ce nombre de points (sous-corpus 1 : toujours accepté)")
    ap.add_argument("--periodes", nargs="+", default=None, help="restreindre à ces périodes (test)")
    ap.add_argument("--marge", type=float, default=0.2,
                    help="jeu B : budget = (somme des minimums par genre) x (1 + marge) ; 0 = composition la plus stricte")
    ap.add_argument("--part-rare", type=float, default=0.5,
                    help="jeu B : genres écartés si leur minimum est < ce pourcentage de la plus petite période")
    ap.add_argument("--tol-oeuvre", type=float, default=0.10,
                    help="tolérance sur les quotas (œuvres entières) : ±tol pour un genre ; pour la masse d'une période, "
                         "à sens unique : jamais sous le budget, au plus +tol au-dessus")
    ap.add_argument("--graine-tirage", type=int, default=0)
    ap.add_argument("--sans-entrainement", action="store_true", help="ne fait que le tirage et les bilans")
    ap.add_argument("--workers", type=int, default=4, help="threads Word2Vec (4 = comme les modèles libres)")
    ap.add_argument("--workers-comptage", type=int, default=8)
    ap.add_argument("--manifest", type=Path, default=config.MANIFEST_CSV)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for jeu in args.jeux:
        if (args.out_dir / jeu).exists():
            shutil.rmtree(args.out_dir / jeu)
    old_sel = args.out_dir / "selection_oeuvres.csv"
    kept_rows = []                      # sélection des jeux NON relancés : conservée (les modèles de ces jeux restent)
    if old_sel.exists():
        with old_sel.open(encoding="utf-8", newline="") as f:
            kept_rows = [r for r in csv.DictReader(f) if r["jeu"] not in args.jeux]
        old_sel.unlink()
    setup_logging(args.out_dir / "entrainement_equilibre.log")
    t_start = time.time()
    log.info("=" * 70 + "\nENTRAÎNEMENT ÉQUILIBRÉ — tirage d'œuvres et modèles\n" + "=" * 70)
    log.info(f"jeux {args.jeux} | jusqu'à {args.sous_corpus} sous-corpus disjoints par période | écart de composition max "
             f"{args.ecart_max} points | marge B {args.marge} | tolérance œuvre {args.tol_oeuvre} | "
             f"{'TIRAGE SEUL' if args.sans_entrainement else 'entraînement'}")
    log.info(f"Réglages Word2Vec : { {**W2V, 'workers': args.workers} }")

    works = load_works(args.manifest, args.workers_comptage)
    periods = [p for p in config.PERIODS if any(w[0] == p for w in works)]
    cells = defaultdict(list)
    for w in works:
        cells[(w[0], w[1])].append(w)
    genres = sorted({w[1] for w in works})
    tok = {(p, g): sum(w[4] for w in cells.get((p, g), [])) for p in periods for g in genres}
    tot_p = {p: sum(tok[(p, g)] for g in genres) for p in periods}
    p_min = min(periods, key=lambda p: tot_p[p])
    log.info(f"Plus petite période : {p_min} ({tot_p[p_min] / 1e6:.2f} M tokens d'entraînement)")

    # Jeu B : genres gardés, parts cibles, budget
    mins = {g: min(tok[(p, g)] for p in periods) for g in genres}
    kept = [g for g in genres if mins[g] >= args.part_rare / 100 * tot_p[p_min]]
    sum_min = sum(mins[g] for g in kept)
    shares_B = {g: mins[g] / sum_min for g in kept}
    budget_B = sum_min * (1 + args.marge)
    budget_A = tot_p[p_min]
    log.info(f"Jeu A : budget {budget_A / 1e6:.2f} M tokens par période, composition naturelle")
    log.info(f"Jeu B : budget {budget_B / 1e6:.2f} M tokens par période (somme des minimums {sum_min / 1e6:.2f} M x {1 + args.marge:.2f}), "
             f"{len(kept)} genres ; écartés : {', '.join(g for g in genres if g not in kept) or 'aucun'}")
    log.info("  parts cibles B : " + ", ".join(f"{g} {100 * s:.1f} %" for g, s in sorted(shares_B.items(), key=lambda x: -x[1])))

    todo_periods = [p for p in periods if not args.periodes or p in args.periodes]

    # ---------- Phase 1 : tirage des sous-corpus disjoints ----------
    subs = {}                     # subs[jeu][période] = [liste d'œuvres du sous-corpus 1, 2, ...]
    sel_rows = []
    for jeu in args.jeux:
        subs[jeu] = {}
        log.info("\n" + "=" * 70 + f"\nJEU {jeu} — tirage des sous-corpus disjoints\n" + "=" * 70)
        for pi, p in enumerate(periods):
            if p not in todo_periods:
                continue
            budget = min(budget_A, tot_p[p]) if jeu == "A" else budget_B
            if jeu == "A":
                shares = {g: tok[(p, g)] / tot_p[p] for g in genres if tok[(p, g)] > 0}
            else:
                shares = shares_B
            pool = {(p, g): list(cells.get((p, g), [])) for g in shares}
            subs[jeu][p] = []
            for k in range(1, args.sous_corpus + 1):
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
                    log.info(f"  {p} : sous-corpus {k} impossible — {refus or 'plus d\'œuvres disponibles'}")
                    break
                names = {w[2] for w in chosen}
                for g in shares:
                    pool[(p, g)] = [w for w in pool[(p, g)] if w[2] not in names]
                subs[jeu][p].append(chosen)
                for w in chosen:
                    sel_rows.append({"jeu": jeu, "sous_corpus": k, "period": p, "macro_genre": w[1], "filename": w[2], "n_tokens": w[4]})
                log.info(f"  {p} : sous-corpus {k} : {len(chosen):>4} œuvres, {n_tok / 1e6:6.2f} M tokens "
                         f"({100 * (n_tok / budget - 1):+.1f} % vs cible) | écart max de composition {dev:4.1f} points ({worst})")
        log.info(f"\n  Jeu {jeu} — nombre de sous-corpus disjoints par période : " +
                 ", ".join(f"{p} {len(v)}" for p, v in subs[jeu].items()))

    # ---------- Phase 2 : entraînement ----------
    if not args.sans_entrainement:
        for jeu in args.jeux:
            k_max = max((len(v) for v in subs[jeu].values()), default=0)
            for k in range(1, k_max + 1):
                out_t = args.out_dir / jeu / f"s{k}"
                out_t.mkdir(parents=True, exist_ok=True)
                log.info("\n" + "=" * 70 + f"\nJEU {jeu} — entraînement du sous-corpus {k}\n" + "=" * 70)
                vocabs = {}
                for pi, p in enumerate(periods):
                    if p not in subs[jeu] or len(subs[jeu][p]) < k:
                        continue
                    rng = np.random.default_rng([args.graine_tirage, 2, pi, k])
                    chosen = subs[jeu][p][k - 1]
                    n_t, n_s, n_v, mins_t, vocab = train_period(chosen, rng, out_t / f"model_free_{p}.bin", args.workers)
                    vocabs[p] = vocab
                    log.info(f"  {p} : {len(chosen)} œuvres → {n_t / 1e6:.2f} M tokens, {n_s:,} blocs de {CHUNK_SIZE}, "
                             f"vocabulaire {n_v:,} mots, {mins_t:.1f} min")
                if len(vocabs) == len(periods):
                    shared = sorted(set.intersection(*vocabs.values()))
                    (out_t / "shared_vocabulary_free.txt").write_text("\n".join(shared) + "\n", encoding="utf-8")
                    log.info(f"  vocabulaire partagé des {len(periods)} périodes : {len(shared):,} mots (modèles libres actuels : 9 672)")
                else:
                    log.info(f"  {len(vocabs)} périodes sur {len(periods)} pour ce sous-corpus : pas de vocabulaire partagé écrit")

    with (args.out_dir / "selection_oeuvres.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["jeu", "sous_corpus", "period", "macro_genre", "filename", "n_tokens"])
        w.writeheader()
        w.writerows(kept_rows + sel_rows)
    log.info(f"\n✓ TERMINÉ en {(time.time() - t_start) / 60:.1f} min — {args.out_dir}")


if __name__ == "__main__":
    main()