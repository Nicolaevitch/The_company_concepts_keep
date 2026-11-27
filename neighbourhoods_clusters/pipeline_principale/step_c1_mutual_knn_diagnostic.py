"""
CLUSTERING — ÉTAPE 1 : DIAGNOSTIC DU GRAPHE DE VOISINS MUTUELS
======================================================================
Pour chaque période, calcule les K plus proches voisins de chaque mot
PARMI LES MOTS COMMUNS AUX 10 PÉRIODES, sur les modèles LIBRES (pas
besoin d'alignement : les voisinages ne dépendent pas de l'orientation
de l'espace).

Deux mots A et B sont "voisins mutuels" dans une période si A est dans
les K voisins de B ET B dans les K voisins de A.

Pour chaque paire, on compte le nombre de périodes où elle est voisine
mutuelle -> poids du lien = n_periodes / 10 (graphe pondéré pour le CPM).

Ce script ne fait PAS de clustering : il produit le graphe et les
statistiques nécessaires pour choisir les règles (seuils, K) avant Leiden.

Emplacements : chemins.py (racine de cluster_devolution). L'ancien projet
est en LECTURE SEULE : le script refuse d'écrire dedans.

Entrées (ancien projet, lecture seule) :
    corpus/models_free/model_free_<période>.bin    (modèles Word2Vec libres)
Périmètre, deux modes :
    par défaut      : corpus/studied_word/studied_words.txt (liste propre,
                      nouveau projet) -> sorties dans clustering/step1_diagnostic
    --vocab-complet : shared_vocabulary_free.txt (9 672 mots, ancien projet)
                      -> sorties dans clustering/step1_diagnostic_full ; c'est
                      ce diagnostic qui fournit k_occurrence.csv au prétraitement
    --common-words  : autre liste (un mot par ligne)
    --recalculer-intersection : intersection des vocabulaires des 10 modèles

Sorties (nouveau projet, --out-dir pour changer) ; les sorties précédentes
de cette étape sont supprimées à chaque lancement :
    common_words.txt        ← liste des mots du périmètre (ordre = index)
    knn_<période>.npz       ← voisins (indices + similarités), réutilisables
    edges_mutual.csv        ← une ligne par paire mutuelle dans >= 1 période
    distribution.csv        ← nb de paires par nb de périodes (mutuel / union)
    threshold_summary.csv   ← graphe obtenu selon le seuil de périodes
    period_stats.csv        ← statistiques par période
    k_occurrence.csv        ← nb de fois où chaque mot est cité comme voisin
                              (diagnostic des hubs)
    diagnostic.log

Usage (depuis /data/corpora/mdejurquet/cluster_devolution) :
    python3 step_c1_mutual_knn_diagnostic.py                  # liste propre
    python3 step_c1_mutual_knn_diagnostic.py --vocab-complet  # 9 672 mots (référence)
    python3 step_c1_mutual_knn_diagnostic.py --k 30 --out-dir corpus/clustering/step1_diagnostic_k30
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import skew

# chemins.py : à la racine de cluster_devolution (ce dossier ou son parent).
# On n'importe PAS config.py : c'est celui de l'ancien projet.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins

# ==============================================================================
# CONFIG (modifiable en ligne de commande)
# ==============================================================================

MODELS_FREE_DIR_DEFAULT = chemins.MODELS_FREE_DIR           # ancien projet, lecture seule
MODEL_PATTERN_DEFAULT = chemins.MODEL_FREE_PATTERN
PERIODS = list(chemins.PERIODS)

K_DEFAULT = 50
BLOCK_SIZE_DEFAULT = 2000      # lignes de la matrice de similarité calculées à la fois
THRESHOLDS = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
TOP_KOCC_LOGGED = 15


# ==============================================================================
# LOGGING
# ==============================================================================

def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mutual_knn_diag")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(log_path, encoding="utf-8", mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


log = logging.getLogger("mutual_knn_diag")


# ==============================================================================
# CHARGEMENT
# ==============================================================================

def load_keyed_vectors(path: Path):
    """Accepte un modèle Word2Vec complet (Word2Vec.save), des KeyedVectors
    (KeyedVectors.save) ou un fichier au format binaire word2vec."""
    from gensim.models import Word2Vec, KeyedVectors
    try:
        return Word2Vec.load(str(path)).wv
    except Exception:
        pass
    try:
        return KeyedVectors.load(str(path))
    except Exception:
        pass
    return KeyedVectors.load_word2vec_format(str(path), binary=True)


def load_models(models_dir: Path, pattern: str, periods: list) -> dict:
    models = {}
    for period in periods:
        path = models_dir / pattern.format(period=period)
        if not path.exists():
            log.error(f"  Modèle introuvable : {path}")
            continue
        models[period] = load_keyed_vectors(path)
        log.info(f"  {period} : {len(models[period].key_to_index):,} mots dans le vocabulaire")
    return models


def build_common_words(models: dict, common_words_file) -> list:
    vocabs = [set(kv.key_to_index) for kv in models.values()]
    intersection = set.intersection(*vocabs)
    if common_words_file is None:
        words = sorted(intersection)
        log.info(f"Mots communs (intersection des vocabulaires) : {len(words):,}")
        return words

    with Path(common_words_file).open("r", encoding="utf-8") as f:
        requested = [line.strip().split("\t")[0] for line in f
                     if line.strip() and not line.startswith("#")]
    requested = sorted(set(requested))
    missing = [w for w in requested if w not in intersection]
    if missing:
        log.warning(f"  {len(missing):,} mots du fichier absents d'au moins un modèle, "
                    f"écartés (ex. : {missing[:10]})")
    words = [w for w in requested if w in intersection]
    log.info(f"Mots communs (fichier fourni) : {len(words):,}")
    return words


# ==============================================================================
# CALCUL DES VOISINS
# ==============================================================================

def normalized_matrix(kv, words: list) -> np.ndarray:
    X = np.stack([kv[w] for w in words]).astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def top_k_neighbors(X: np.ndarray, k: int, block_size: int):
    """K plus proches voisins (cosinus) de chaque ligne de X parmi les
    lignes de X, le mot lui-même exclu. Calcul par blocs pour limiter la
    mémoire (bloc de b lignes : matrice b x n)."""
    n = X.shape[0]
    idx = np.empty((n, k), dtype=np.int32)
    sims = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        S = X[start:end] @ X.T
        S[np.arange(end - start), np.arange(start, end)] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        idx[start:end] = part
        sims[start:end] = np.take_along_axis(S, part, axis=1)
    return idx, sims


def knn_to_sparse(idx: np.ndarray, sims: np.ndarray, n: int):
    """A[i, j] = 1 si j est dans les K voisins de i (relation orientée)."""
    k = idx.shape[1]
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = idx.ravel()
    A = sp.csr_matrix((np.ones(n * k, dtype=np.int8), (rows, cols)), shape=(n, n))
    A_sim = sp.csr_matrix((sims.ravel(), (rows, cols)), shape=(n, n))
    return A, A_sim


# ==============================================================================
# OUTILS
# ==============================================================================

def upper_coo(mat):
    c = sp.triu(mat, k=1).tocoo()
    return c.row.astype(np.int64), c.col.astype(np.int64), c.data


def lookup(keys_query: np.ndarray, keys_ref: np.ndarray, data_ref: np.ndarray):
    order = np.argsort(keys_ref)
    ks, ds = keys_ref[order], data_ref[order]
    pos = np.searchsorted(ks, keys_query)
    pos = np.clip(pos, 0, len(ks) - 1)
    found = ks[pos] == keys_query
    out = np.zeros(len(keys_query), dtype=ds.dtype)
    out[found] = ds[pos[found]]
    return out


def graph_summary(n: int, rows: np.ndarray, cols: np.ndarray) -> dict:
    G = sp.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    G = (G + G.T).tocsr()
    degree = np.diff(G.indptr)
    connected = degree > 0
    _, labels = connected_components(G, directed=False)
    comp_sizes = np.bincount(labels[connected]) if connected.any() else np.array([0])
    comp_sizes = comp_sizes[comp_sizes > 0]
    return {
        "edges": len(rows),
        "isolated_words": int((~connected).sum()),
        "pct_isolated": round(100 * (~connected).sum() / n, 2),
        "mean_degree_connected": round(float(degree[connected].mean()), 2) if connected.any() else 0,
        "n_components_size_ge2": int((comp_sizes >= 2).sum()),
        "n_components_size_ge3": int((comp_sizes >= 3).sum()),
        "largest_component": int(comp_sizes.max()) if len(comp_sizes) else 0,
        "pct_in_largest": round(100 * comp_sizes.max() / n, 2) if len(comp_sizes) else 0,
    }


SORTIES = ["common_words.txt", "edges_mutual.csv", "distribution.csv", "threshold_summary.csv",
           "period_stats.csv", "k_occurrence.csv", "diagnostic.log"]


def nettoyer_sorties(out_dir: Path):
    """Crée le dossier de sortie et supprime les sorties d'un lancement précédent
    (uniquement les fichiers de cette étape, jamais le reste du dossier)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SORTIES:
        (out_dir / name).unlink(missing_ok=True)
    for f in out_dir.glob("knn_*.npz"):
        f.unlink()


def write_csv(path: Path, rows: list, fields: list):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=MODELS_FREE_DIR_DEFAULT)
    parser.add_argument("--model-pattern", type=str, default=MODEL_PATTERN_DEFAULT,
                        help="Nom des fichiers, avec {period}. Ex : model_{period}.bin")
    parser.add_argument("--common-words", type=Path, default=None,
                        help="Fichier des mots du périmètre (un par ligne). Par défaut : "
                             "corpus/studied_word/studied_words.txt")
    parser.add_argument("--vocab-complet", action="store_true",
                        help="Périmètre = les 9 672 mots communs (shared_vocabulary_free.txt), "
                             "sorties dans step1_diagnostic_full (référence du prétraitement)")
    parser.add_argument("--recalculer-intersection", action="store_true",
                        help="Périmètre = intersection des vocabulaires des 10 modèles")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Par défaut : clustering/step1_diagnostic (ou _full avec --vocab-complet)")
    parser.add_argument("--k", type=int, default=K_DEFAULT)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE_DEFAULT)
    args = parser.parse_args()

    if args.recalculer_intersection:
        common_file = None
    elif args.common_words is not None:
        common_file = args.common_words
    elif args.vocab_complet:
        common_file = chemins.SHARED_VOCAB
    else:
        common_file = chemins.STUDIED_WORDS
    if args.out_dir is None:
        args.out_dir = chemins.DIAG_FULL_DIR if args.vocab_complet else chemins.DIAG_DIR
    args.out_dir = chemins.verifier_ecriture(args.out_dir)
    if common_file is not None and not Path(common_file).exists():
        raise SystemExit(f"Périmètre introuvable : {common_file}"
                         + ("\n(lancer d'abord le prétraitement, ou --vocab-complet)"
                            if common_file == chemins.STUDIED_WORDS else ""))

    nettoyer_sorties(args.out_dir)
    global log
    log = setup_logging(args.out_dir / "diagnostic.log")

    log.info("=" * 60)
    log.info("DIAGNOSTIC DU GRAPHE DE VOISINS MUTUELS")
    log.info("=" * 60)
    log.info(f"Modèles  : {args.models_dir} ({args.model_pattern})")
    log.info(f"K        : {args.k}")
    log.info(f"Sortie   : {args.out_dir}")

    t0 = time.time()
    models = load_models(args.models_dir, args.model_pattern, PERIODS)
    if len(models) < len(PERIODS):
        log.error(f"{len(models)}/{len(PERIODS)} modèles chargés — abandon "
                  f"(vérifier --models-dir et --model-pattern)")
        return
    periods = list(models.keys())
    n_periods = len(periods)

    log.info(f"Périmètre : {common_file or 'intersection des vocabulaires des 10 modèles'}")
    words = build_common_words(models, common_file)
    n = len(words)
    if n <= args.k + 1:
        log.error("Trop peu de mots pour ce K — abandon")
        return
    with (args.out_dir / "common_words.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")

    # ---- Accumulateurs sur les 10 périodes ----
    count_mutual = sp.csr_matrix((n, n), dtype=np.int32)
    count_union = sp.csr_matrix((n, n), dtype=np.int32)
    mask_mutual = sp.csr_matrix((n, n), dtype=np.int32)     # bit p = mutuel en période p
    sim_sum_mutual = sp.csr_matrix((n, n), dtype=np.float32)
    k_occurrence = np.zeros((n_periods, n), dtype=np.int32)

    period_rows = []
    prev_A = None

    log.info("\nCalcul des voisins par période...")
    for p, period in enumerate(periods):
        tp = time.time()
        X = normalized_matrix(models[period], words)
        idx, sims = top_k_neighbors(X, args.k, args.block_size)
        np.savez_compressed(args.out_dir / f"knn_{period}.npz", idx=idx, sims=sims)

        A, A_sim = knn_to_sparse(idx, sims, n)
        M = A.multiply(A.T).tocsr()          # voisins mutuels (symétrique)
        U = A.maximum(A.T).tocsr()           # union (symétrique)

        count_mutual = count_mutual + M.astype(np.int32)
        count_union = count_union + U.astype(np.int32)
        mask_mutual = mask_mutual + M.astype(np.int32) * (1 << p)
        sim_sum_mutual = sim_sum_mutual + A_sim.multiply(M).astype(np.float32)

        kocc = np.asarray(A.sum(axis=0)).ravel()
        k_occurrence[p] = kocc

        row = {
            "period": period,
            "mutual_pairs": M.nnz // 2,
            "pct_knn_links_mutual": round(100 * M.nnz / (n * args.k), 2),
            "words_without_mutual": int((np.diff(M.indptr) == 0).sum()),
            "mean_sim_kth_neighbor": round(float(np.sort(sims, axis=1)[:, 0].mean()), 4),
            "kocc_max": int(kocc.max()),
            "kocc_skew": round(float(skew(kocc)), 3),
            "words_never_cited": int((kocc == 0).sum()),
            "jaccard_knn_with_prev_mean": "",
            "jaccard_knn_with_prev_median": "",
        }
        if prev_A is not None:
            overlap = np.asarray(A.multiply(prev_A).sum(axis=1)).ravel()
            jac = overlap / (2 * args.k - overlap)
            row["jaccard_knn_with_prev_mean"] = round(float(jac.mean()), 4)
            row["jaccard_knn_with_prev_median"] = round(float(np.median(jac)), 4)
        prev_A = A
        period_rows.append(row)

        log.info(f"  {period} : {row['mutual_pairs']:,} paires mutuelles "
                 f"({row['pct_knn_links_mutual']} % des liens kNN), "
                 f"{row['words_without_mutual']:,} mots sans voisin mutuel, "
                 f"Jaccard avec période préc. = {row['jaccard_knn_with_prev_mean'] or '—'} "
                 f"[{time.time() - tp:.1f}s]")

    write_csv(args.out_dir / "period_stats.csv", period_rows, list(period_rows[0].keys()))

    # ---- Distribution du nombre de périodes ----
    r_m, c_m, cnt_m = upper_coo(count_mutual)
    r_u, c_u, cnt_u = upper_coo(count_union)
    dist_m = np.bincount(cnt_m, minlength=n_periods + 1)
    dist_u = np.bincount(cnt_u, minlength=n_periods + 1)
    dist_rows = []
    for t in range(1, n_periods + 1):
        dist_rows.append({
            "n_periods": t,
            "pairs_mutual_exactly": int(dist_m[t]),
            "pairs_mutual_at_least": int(dist_m[t:].sum()),
            "pairs_union_exactly": int(dist_u[t]),
            "pairs_union_at_least": int(dist_u[t:].sum()),
        })
    write_csv(args.out_dir / "distribution.csv", dist_rows, list(dist_rows[0].keys()))

    log.info("\nDistribution des paires selon le nb de périodes (mutuel | union) :")
    for r in dist_rows:
        log.info(f"  {r['n_periods']:>2} périodes : {r['pairs_mutual_exactly']:>9,} | "
                 f"{r['pairs_union_exactly']:>9,}")

    # ---- Graphe obtenu selon le seuil (voisins mutuels) ----
    log.info("\nGraphe des voisins mutuels selon le seuil minimal de périodes :")
    thr_rows = []
    for t in THRESHOLDS:
        if t > n_periods:
            continue
        sel = cnt_m >= t
        s = graph_summary(n, r_m[sel], c_m[sel])
        s = {"min_periods": t, **s}
        thr_rows.append(s)
        log.info(f"  >= {t:>2} : {s['edges']:>9,} liens | {s['isolated_words']:>5,} mots isolés "
                 f"({s['pct_isolated']} %) | degré moyen {s['mean_degree_connected']} | "
                 f"plus grande composante {s['largest_component']:,} ({s['pct_in_largest']} %)")
    write_csv(args.out_dir / "threshold_summary.csv", thr_rows, list(thr_rows[0].keys()))

    # ---- Table des liens (pondérée) ----
    keys_m = r_m * n + c_m
    cnt_u_for_m = lookup(keys_m, r_u * n + c_u, cnt_u)
    r_mask, c_mask, mask_data = upper_coo(mask_mutual)
    mask_for_m = lookup(keys_m, r_mask * n + c_mask, mask_data)
    r_s, c_s, sim_data = upper_coo(sim_sum_mutual)
    sim_for_m = lookup(keys_m, r_s * n + c_s, sim_data)

    edges_path = args.out_dir / "edges_mutual.csv"
    with edges_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word_a", "word_b", "n_periods_mutual", "weight",
                         "n_periods_union", "mean_sim", "pattern"])
        for i, j, cm, cu, mk, ss in zip(r_m, c_m, cnt_m, cnt_u_for_m, mask_for_m, sim_for_m):
            pattern = "".join("1" if (mk >> p) & 1 else "0" for p in range(n_periods))
            writer.writerow([words[i], words[j], int(cm), round(cm / n_periods, 2),
                             int(cu), round(float(ss) / cm, 4), pattern])
    log.info(f"\nLiens exportés : {edges_path} ({len(r_m):,} paires mutuelles dans >= 1 période)")
    log.info("  pattern : un caractère par période, dans l'ordre chronologique (1 = mutuels)")

    # ---- k-occurrence (diagnostic des hubs) ----
    mean_kocc = k_occurrence.mean(axis=0)
    order = np.argsort(-mean_kocc)
    kocc_rows = [{
        "word": words[i],
        "mean_k_occurrence": round(float(mean_kocc[i]), 2),
        "min_k_occurrence": int(k_occurrence[:, i].min()),
        "max_k_occurrence": int(k_occurrence[:, i].max()),
    } for i in order]
    write_csv(args.out_dir / "k_occurrence.csv", kocc_rows, list(kocc_rows[0].keys()))
    log.info(f"\nMots les plus souvent cités comme voisins (moyenne sur les périodes, K = {args.k}) :")
    for r in kocc_rows[:TOP_KOCC_LOGGED]:
        log.info(f"  {r['word']:<20} {r['mean_k_occurrence']:>8}")

    log.info(f"\n✓ TERMINÉ en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()