"""
ÉTAPE 1 — DES MOTS AUX BULLES
======================================================================
Pour chaque mot central et chaque décennie, sa BULLE = ses K plus proches
voisins (cosinus, K = 50) parmi les mots étudiés. Aucun alignement entre
décennies : la liste des voisins d'un mot ne dépend pas de l'orientation de
l'espace (Gonen et al. 2020). Les variantes graphiques du mot central
(république / republique) sont retirées et remplacées par les voisins suivants.

Mesures de chaque bulle, décennie par décennie :
  DENSITÉ        pour chaque membre, part de ses propres K voisins qui sont aussi
                 dans la bulle (/ K − 1) ; densité = moyenne sur les membres.
                 Une bulle dense est un champ resserré.
  RENOUVELLEMENT 1 − Jaccard entre la bulle et celle de la décennie précédente ;
                 z = écart au renouvellement moyen de TOUS les mots étudiés pour la
                 même transition, en écarts types (> 0 : la bulle change plus que
                 les autres mots).
  STABILITÉ      degré de stabilité d'un membre = nombre de décennies (sur 10) où il
                 est dans la bulle ; classes stable (10), proche (7-9), neutre (4-6),
                 instable (1-3). Stabilité de la bulle à une décennie = moyenne des
                 degrés de ses membres / 10. Sur le siècle = somme des degrés de tous
                 les voisins distincts / (10 × leur nombre).

Les 5 modèles (Word2Vec et 4 BERT, corpus harmonisé en tokens et en genres, jeu B) sont traités
l'un après l'autre, chacun dans son dossier (voir sources.py) ; jamais mélangés.

Entrées (lecture seule) :
    voisins de chaque modèle : common_words.txt, knn_<période>.npz (étape 0)
    corpus/studied_word/decisions.csv               mots centraux (central_role = lemme)
    corpus/studied_word/variant_groups.csv          variantes graphiques
Sorties : corpus/pipeline_bulles/<modèle>_B_s<k>_k<K>/1_bulles/
    membres.csv      bulle, décennie, membre, rang, similarité, voisins dans la bulle,
                     part, réciproque, degré et classe de stabilité
    bulles.csv       bulle, décennie : taille, densité, stabilité, renouvellement, z
    siecle.csv       une ligne par bulle : moyennes du siècle, classes de ses voisins
    macro.csv        une ligne par décennie : moyennes sur toutes les bulles
    etape_1.log

Usage (depuis /data/corpora/mdejurquet/cluster_devolution) :
    python3 pipeline_bulles/etape_1_bulles.py                          # les 5 modèles, sous-corpus 1
    python3 pipeline_bulles/etape_1_bulles.py --modeles word2vec dalembert
    python3 pipeline_bulles/etape_1_bulles.py --sous-corpus 2
"""
import argparse
import csv
import logging
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins  # noqa: E402
import sources  # noqa: E402

PERIODS = list(chemins.PERIODS)
K = 50
CLASSES = [("stable", 10, 10), ("proche", 7, 9), ("neutre", 4, 6), ("instable", 1, 3)]


def classes_pour(n):
    """Classes de stabilité pour n décennies (10 : 10 / 7-9 / 4-6 / 1-3 ; 9 : 9 / 7-8 / 4-6 / 1-3)."""
    import math
    a, b = math.ceil(0.7 * n - 1e-9), math.ceil(0.4 * n - 1e-9)
    return [("stable", n, n), ("proche", a, n - 1), ("neutre", b, a - 1), ("instable", 1, b - 1)]
EXEMPLES = ["roi", "citoyen", "nation", "liberté", "république", "peuple", "religion", "société"]
log = logging.getLogger("etape_1")


def setup_logging(path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def strip_accents(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")


def load_central_words(decisions, word_idx):
    hubs, absent = [], []
    with open(decisions, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("central_role") == "lemme" and row.get("decision") != "ecarte":
                (hubs if row["word"] in word_idx else absent).append(row["word"])
    if absent:
        log.info(f"  {len(absent)} mots centraux absents des mots étudiés (ex. : {absent[:8]})")
    return sorted(set(hubs))


def load_variants(words, word_idx):
    """indice d'un mot -> indices de ses variantes graphiques (même forme sans accents,
    ou même groupe dans variant_groups.csv)."""
    groups, by_key = defaultdict(set), defaultdict(list)
    for w in words:
        by_key[strip_accents(w)].append(word_idx[w])
    for members in by_key.values():
        for i in members:
            groups[i].update(m for m in members if m != i)
    vg = chemins.STUDIED_WORD_DIR / "variant_groups.csv"
    if vg.exists():
        with open(vg, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                members = [word_idx[w] for w in row["words"].split("|") if w in word_idx]
                for i in members:
                    groups[i].update(m for m in members if m != i)
    return {i: g for i, g in groups.items() if g}


def bubbles_for_period(knn_dir, period, k, variants):
    """Les k premiers voisins de chaque mot, variantes retirées et remplacées (-1 si la
    liste ne suffit pas)."""
    data = np.load(knn_dir / f"knn_{period}.npz")
    order = np.argsort(-data["sims"], axis=1)
    idx = np.take_along_axis(data["idx"], order, axis=1)
    sims = np.take_along_axis(data["sims"], order, axis=1)
    if k > idx.shape[1]:
        raise SystemExit(f"K = {k} > {idx.shape[1]} voisins dans knn_{period}.npz")
    out_i, out_s = idx[:, :k].astype(np.int64), sims[:, :k].astype(np.float32)
    for i, var in variants.items():
        keep = ~np.isin(idx[i], list(var))
        ki, ks = idx[i][keep][:k], sims[i][keep][:k]
        out_i[i] = -1
        out_s[i] = 0
        out_i[i, :len(ki)] = ki
        out_s[i, :len(ks)] = ks
    return out_i, out_s


def bubble_matrix(bub, n):
    rows = np.repeat(np.arange(n), bub.shape[1])
    cols = bub.ravel()
    ok = cols >= 0
    return sp.csr_matrix((np.ones(ok.sum(), dtype=np.int8), (rows[ok], cols[ok])), shape=(n, n))


def classe(deg):
    return next(c for c, lo, hi in CLASSES if lo <= deg <= hi)


def traiter(modele, knn_dir, out, k, decisions, sc=1):
    """Une source (un modèle) : des voisins aux bulles."""
    effaces = sources.effacer_aval(modele, sc, k, depuis=1)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "etape_1.log")
    for d in effaces:
        log.info(f"ancienne version effacée : {d}")
    log.info("=" * 70)
    log.info(f"ÉTAPE 1 — DES MOTS AUX BULLES — {sources.LIBELLES[modele]}")
    log.info("=" * 70)
    log.info(f"Voisins : {knn_dir}\nSortie  : {out}\nK = {k}")
    pool = np.load(knn_dir / f"knn_{PERIODS[0]}.npz")["idx"].shape[1]
    if pool < 2 * k:
        log.info(f"  ! seulement {pool} voisins par mot dans les fichiers knn : les variantes graphiques retirées "
                 f"ne peuvent pas être remplacées (recalculer les voisins avec --k {2 * k})")
    t0 = time.time()

    words = [l.rstrip("\n") for l in open(knn_dir / "common_words.txt", encoding="utf-8") if l.strip()]
    n, n_p = len(words), len(PERIODS)
    word_idx = {w: i for i, w in enumerate(words)}
    hubs = load_central_words(decisions, word_idx)
    hid = np.array([word_idx[h] for h in hubs])
    variants = load_variants(words, word_idx)
    log.info(f"Mots étudiés : {n:,} | mots centraux (bulles) : {len(hubs):,} | mots à variantes : {len(variants):,}")

    B, S, M = [], [], []
    for p in PERIODS:
        b, s = bubbles_for_period(knn_dir, p, k, variants)
        B.append(b)
        S.append(s)
        M.append(bubble_matrix(b, n))
    short = int(sum((B[k][hid] < 0).any(axis=1).sum() for k in range(n_p)))
    if short:
        log.info(f"  ! {short} bulles (mot × décennie) ont moins de {k} membres après retrait des variantes")

    # ---- degré de stabilité de chaque membre : nombre de décennies dans la bulle ----
    deg = []                                        # deg[h] : {membre: nombre de décennies}
    for hi, h in enumerate(hid):
        c = Counter()
        for k in range(n_p):
            c.update(int(j) for j in B[k][h] if j >= 0)
        deg.append(c)

    # ---- renouvellement : Jaccard avec la décennie précédente, pour tous les mots ----
    def jaccard_rows(A, Bm):
        o = np.asarray(A.multiply(Bm).sum(axis=1)).ravel()
        return o / np.maximum(np.diff(A.indptr) + np.diff(Bm.indptr) - o, 1)

    ren = np.full((len(hubs), n_p), np.nan)
    zren = np.full((len(hubs), n_p), np.nan)
    ren_tous = [None] * n_p
    for k in range(1, n_p):
        r_all = 1 - jaccard_rows(M[k - 1], M[k])
        mu, sd = float(r_all.mean()), float(r_all.std()) or 1.0
        ren_tous[k] = mu
        ren[:, k] = r_all[hid]
        zren[:, k] = (r_all[hid] - mu) / sd

    # ---- densité, stabilité ; membres ----
    mem_rows, bul_rows = [], []
    dens = np.zeros((len(hubs), n_p))
    stab = np.zeros((len(hubs), n_p))
    for k, p in enumerate(PERIODS):
        A = M[k]
        for hi, (h, i) in enumerate(zip(hubs, hid)):
            bub = B[k][i]
            ok = bub >= 0
            bub, sims = bub[ok], S[k][i][ok]
            size = len(bub)
            counts = np.asarray(A[bub][:, bub].sum(axis=1)).ravel()
            parts = counts / max(size - 1, 1)
            recip = np.asarray(A[bub, i].todense()).ravel() > 0
            dg = np.array([deg[hi][int(j)] for j in bub])
            dens[hi, k] = parts.mean() if size else 0
            stab[hi, k] = dg.mean() / n_p if size else 0
            bul_rows.append({"bulle": h, "period": p, "taille": size,
                             "densite": round(float(dens[hi, k]), 4),
                             "stabilite": round(float(stab[hi, k]), 4),
                             "renouvellement": "" if np.isnan(ren[hi, k]) else round(float(ren[hi, k]), 4),
                             "z_renouvellement": "" if np.isnan(zren[hi, k]) else round(float(zren[hi, k]), 3),
                             "similarite_moyenne": round(float(sims.mean()) if size else 0, 4)})
            for rank, (j, s, c, pt, r, d) in enumerate(zip(bub, sims, counts, parts, recip, dg), start=1):
                mem_rows.append({"bulle": h, "period": p, "membre": words[j], "rang": rank,
                                 "similarite": round(float(s), 4), "voisins_dans_bulle": int(c),
                                 "part_dans_bulle": round(float(pt), 3), "reciproque": int(r),
                                 "degre_stabilite": int(d), "classe_stabilite": classe(int(d))})
    write_csv(out / "membres.csv", mem_rows)
    write_csv(out / "bulles.csv", bul_rows)
    del mem_rows

    # ---- siècle : une ligne par bulle ----
    sie_rows = []
    for hi, h in enumerate(hubs):
        d = deg[hi]
        cl = Counter(classe(v) for v in d.values())
        r = ren[hi, 1:]
        sie_rows.append({
            "bulle": h, "densite": round(float(dens[hi].mean()), 4),
            "stabilite": round(sum(d.values()) / (n_p * len(d)), 4) if d else "",
            "renouvellement": round(float(np.nanmean(r)), 4), "z_renouvellement": round(float(np.nanmean(zren[hi, 1:])), 3),
            "renouvellement_max": round(float(np.nanmax(r)), 4),
            "transition_max": f"{PERIODS[int(np.nanargmax(r)) ]}→{PERIODS[int(np.nanargmax(r)) + 1]}",
            "renouvellement_premiere_derniere": round(float(1 - jaccard_rows(M[0][[hid[hi]]], M[-1][[hid[hi]]])[0]), 4),
            "densite_debut": round(float(dens[hi, 0]), 4), "densite_fin": round(float(dens[hi, -1]), 4),
            "n_voisins_distincts": len(d),
            **{f"n_{c}": cl.get(c, 0) for c, _, _ in CLASSES},
            "voisins_stables": " ".join(words[j] for j, v in sorted(d.items(), key=lambda x: -x[1]) if v == n_p)})
    write_csv(out / "siecle.csv", sie_rows)

    # ---- macro : une ligne par décennie ----
    mac_rows = []
    for k, p in enumerate(PERIODS):
        mac_rows.append({"period": p, "densite": round(float(dens[:, k].mean()), 4),
                         "stabilite": round(float(stab[:, k].mean()), 4),
                         "renouvellement": "" if k == 0 else round(float(np.nanmean(ren[:, k])), 4),
                         "renouvellement_tous_les_mots": "" if k == 0 else round(ren_tous[k], 4),
                         "z_renouvellement_moyen": "" if k == 0 else round(float(np.nanmean(zren[:, k])), 3)})
    write_csv(out / "macro.csv", mac_rows)

    log.info("\nMOYENNES DES BULLES PAR DÉCENNIE")
    log.info(f"  {'décennie':<10} {'densité':>8} {'stabilité':>10} {'renouvellement':>15} {'(tous les mots)':>16}")
    for r in mac_rows:
        f = lambda v: "      –" if v == "" else f"{100 * v:6.1f} %"
        log.info(f"  {r['period']:<10} {r['densite']:>8.3f} {100 * r['stabilite']:>8.1f} % {f(r['renouvellement']):>15} "
                 f"{f(r['renouvellement_tous_les_mots']):>16}")
    sie = {r["bulle"]: r for r in sie_rows}
    log.info("\nEXEMPLES (siècle) : densité | stabilité | renouvellement moyen | z")
    for w in EXEMPLES:
        if w in sie:
            r = sie[w]
            log.info(f"  {w:<12} {r['densite']:.3f} | {100 * r['stabilite']:.1f} % | {100 * r['renouvellement']:.1f} % | {r['z_renouvellement']:+.2f}")
    order = sorted(sie_rows, key=lambda r: -r["z_renouvellement"])
    log.info("\n  bulles qui changent le plus (z moyen) : " + ", ".join(f"{r['bulle']} ({r['z_renouvellement']:+.2f})" for r in order[:12]))
    log.info("  bulles qui changent le moins           : " + ", ".join(f"{r['bulle']} ({r['z_renouvellement']:+.2f})" for r in order[-12:]))
    log.info(f"\n✓ TERMINÉ en {time.time() - t0:.0f} s — sorties dans {out}")


def main():
    ap = argparse.ArgumentParser()
    sources.ajouter_arguments(ap)
    ap.add_argument("--decisions", type=Path, default=chemins.STUDIED_WORD_DIR / "decisions.csv")
    args = ap.parse_args()
    global PERIODS, CLASSES
    PERIODS = sources.appliquer(args)
    CLASSES = classes_pour(len(PERIODS))
    faits, manquants = [], []
    for modele in args.modeles:
        knn_dir = sources.knn_dir(modele, args.sous_corpus).resolve()
        if not (knn_dir / "common_words.txt").exists():
            manquants.append(f"{modele} ({knn_dir})")
            print(f"\n✗ {sources.LIBELLES[modele]} : voisins introuvables dans {knn_dir} — lancer etape_0_voisins.py")
            continue
        out = chemins.verifier_ecriture(sources.sortie(modele, args.sous_corpus, args.k) / "1_bulles")
        traiter(modele, knn_dir, out, args.k, args.decisions, args.sous_corpus)
        faits.append(modele)
    print(f"\nÉtape 1 faite pour : {', '.join(faits) or 'aucun modèle'}"
          + (f"\nSans voisins : {'; '.join(manquants)}" if manquants else ""))


if __name__ == "__main__":
    main()