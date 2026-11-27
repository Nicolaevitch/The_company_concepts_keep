"""
ÉTAPE 2 — DES BULLES AUX CLUSTERS (INFOMAP)
======================================================================
Les bulles de l'étape 1 sont regroupées en clusters par une marche aléatoire
(Infomap ; Rosvall et Bergstrom 2008).

GRAPHE. Chaque bulle est reliée à ses m plus proches membres et à son mot central.
Le marcheur va d'une bulle à l'un de ses mots, puis de ce mot à une bulle qui le
contient : deux bulles sont proches quand elles partagent des mots, surtout des mots
que peu d'autres bulles portent. Les clusters sont les groupes de bulles où le
marcheur reste piégé.

RÉGLAGES (une grille ; chaque réglage a son dossier m<m>_t<t>_r<r>/) :
  m  membres reliés par bulle (moins = moins de recouvrement, clusters plus fins) ;
  t  temps de Markov (plus petit = le marcheur regarde moins loin, clusters plus petits) ;
  r  lien entre décennies. r = 0 : chaque décennie est découpée seule (les numéros de
     clusters ne se suivent pas d'une décennie à l'autre). r > 0 : les 10 décennies sont
     empilées et, à chaque pas, le marcheur passe à la même bulle (ou au même mot) de la
     décennie voisine avec la probabilité r (Infomap multicouche ; De Domenico et al.
     2015 ; Aslak, Rosvall et Lehmann 2018) : un cluster garde son numéro sur le siècle.

MESURES
  Bulle dans son cluster, à une décennie :
    centralité  probabilité qu'un pas parti de la bulle arrive sur une autre bulle de son
                cluster (moyenne sur ses mots w de (n_C(w) − 1) / d(w), d(w) = bulles qui
                portent w, n_C(w) = bulles du cluster qui le portent). Les HUBS d'un
                cluster sont ses bulles les plus centrales.
    liens       part de sa proximité (somme, sur les mots partagés, de 1 / d(w)) qui va
                vers chaque cluster, le sien compris.
  Cluster, à une décennie (comparée à la précédente, N−1) :
    densité         centralité moyenne de ses bulles ;
    stabilité       part de ses bulles de N−1 qui y sont encore ;
    renouvellement  1 − Jaccard entre son vocabulaire (mots de ses bulles) et celui de
                    N−1 : sur tous les mots, sur le cœur (mots portés par au moins 2 de
                    ses bulles), ou pondéré par le nombre de bulles qui portent chaque mot.
  Bulle sur le siècle : parcours, changements de cluster, stabilité (part des transitions
    sans changement), centralité moyenne, nombre de décennies où elle est hub (parmi les
    3 plus centrales d'un cluster d'au moins 10 bulles).
  Macro, une valeur par décennie, sur les clusters d'au moins 3 bulles.
  Stabilité, renouvellement, changements et lignées n'ont de sens que pour r > 0.

Les 5 modèles (Word2Vec et 4 BERT) sont traités l'un après l'autre, chacun dans son dossier
(voir sources.py) ; jamais mélangés. Compter 10 à 15 minutes par modèle pour la grille complète.

Entrée (lecture seule) : corpus/pipeline_bulles/<modèle>_B_s<k>_k<K>/1_bulles/membres.csv
Sorties : corpus/pipeline_bulles/<modèle>_B_s<k>_k<K>/2_clusters/
    resume.csv                       une ligne par réglage et décennie
    etape_2.log
    m<m>_t<t>_r<r>/
        clusters_decennies.csv       (décennie, cluster) : taille, densité, hubs, mots, stabilité,
                                     renouvellements, mots et bulles entrés et sortis, clusters voisins
        clusters_siecle.csv          un cluster sur le siècle : statut, tailles, moyennes, hubs récurrents
        bulles_decennies.csv         (décennie, bulle) : cluster, centralité, rang, liens vers les clusters
        bulles_siecle.csv            une bulle sur le siècle : parcours, changements, stabilité, hub
        macro.csv                    une ligne par décennie

Usage :
    pip install infomap
    python3 pipeline_bulles/etape_2_clusters.py
    python3 pipeline_bulles/etape_2_clusters.py --modeles dalembert --membres 20 --markov 1 --r 0 0.05
"""
import argparse
import collections
import csv
import logging
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins  # noqa: E402
import sources  # noqa: E402

PERIODS = list(chemins.PERIODS)
NP = len(PERIODS)
N_HUBS, N_MOTS, N_LIENS, N_VOISINS = 10, 15, 6, 6
SEED = 42
WORD_OFFSET = 1_000_000
log = logging.getLogger("etape_2")


def setup_logging(path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def fnum(x, nd=4):
    return "" if x is None else round(float(x), nd)


def mean(v):
    v = [x for x in v if x is not None]
    return statistics.mean(v) if v else None


# ------------------------------------------------------------------------------ Infomap
def run_infomap(members, hubs, word_id, t, r, essais):
    """members[p][h] = ensemble de mots. Renvoie cl[p][h] : cluster brut (identifiant Infomap ;
    pour r = 0, unique à chaque décennie)."""
    from infomap import Infomap
    hub_id = {h: i for i, h in enumerate(hubs)}
    cl = {p: {} for p in PERIODS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if r > 0:                                 # les 10 décennies ensemble
            im = Infomap(two_level=True, silent=True, num_trials=essais, seed=SEED, markov_time=t,
                         multilayer_relax_rate=r, multilayer_relax_limit=1)
            for L, p in enumerate(PERIODS, start=1):
                for h, ws in members[p].items():
                    for w in ws:
                        im.add_multilayer_intra_link(L, hub_id[h], WORD_OFFSET + word_id[w], 1.0)
            im.run()
            for node in im.nodes:
                if node.node_id < WORD_OFFSET:
                    cl[PERIODS[node.layer_id - 1]][hubs[node.node_id]] = node.module_id
        else:                                     # chaque décennie seule
            for k, p in enumerate(PERIODS):
                im = Infomap(two_level=True, silent=True, num_trials=essais, seed=SEED, markov_time=t)
                for h, ws in members[p].items():
                    for w in ws:
                        im.add_link(hub_id[h], WORD_OFFSET + word_id[w], 1.0)
                im.run()
                for node in im.nodes:
                    if node.node_id < WORD_OFFSET:
                        cl[p][hubs[node.node_id]] = (k + 1) * 100_000 + node.module_id
    return cl


# ------------------------------------------------------------------------------ un réglage
def analyse(members, hubs, word_id, m, t, r, essais, out):
    linked = r > 0
    raw = run_infomap(members, hubs, word_id, t, r, essais)
    # numéros : par taille totale sur le siècle (r > 0) ; décennie par décennie, puis par taille (r = 0)
    if linked:
        tot = collections.Counter(c for p in PERIODS for c in raw[p].values())
        renum = {c: i + 1 for i, (c, _) in enumerate(tot.most_common())}
    else:
        renum, nxt = {}, 1
        for p in PERIODS:
            for c, _ in collections.Counter(raw[p].values()).most_common():
                renum[c] = nxt
                nxt += 1
    cl = {p: {h: renum[c] for h, c in raw[p].items()} for p in PERIODS}

    cent, rank, size = {}, {}, {}
    voc, coh, mem_b, vois, liens = {}, {}, {}, {}, {}
    for p in PERIODS:
        mem = members[p]
        if not mem:
            continue
        bub = sorted(mem)
        d = collections.Counter(w for h in bub for w in mem[h])
        groups = collections.defaultdict(list)
        for h in bub:
            groups[cl[p][h]].append(h)
        n_c = {c: collections.Counter(w for h in hs for w in mem[h]) for c, hs in groups.items()}
        for c, hs in groups.items():
            size[(c, p)] = len(hs)
            voc[(c, p)] = n_c[c]
            mem_b[(c, p)] = set(hs)
            for h in hs:
                cent[(p, h)] = sum((n_c[c][w] - 1) / d[w] for w in mem[h]) / len(mem[h])
            for k, h in enumerate(sorted(hs, key=lambda x: -cent[(p, x)]), start=1):
                rank[(p, h)] = k
            coh[(c, p)] = statistics.mean(cent[(p, h)] for h in hs)
        # proximité entre bulles : W = M D^-1 M^T (sans la bulle elle-même)
        words = sorted(d)
        wi = {w: i for i, w in enumerate(words)}
        rows = [i for i, h in enumerate(bub) for _ in mem[h]]
        cols = [wi[w] for h in bub for w in mem[h]]
        Mx = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(bub), len(words)))
        Wb = Mx @ sparse.diags(1.0 / np.array([d[w] for w in words])) @ Mx.T
        ids = sorted(groups)
        ci = {c: k for k, c in enumerate(ids)}
        C = sparse.csr_matrix((np.ones(len(bub)), (np.arange(len(bub)), [ci[cl[p][h]] for h in bub])),
                              shape=(len(bub), len(ids)))
        BC = np.asarray((Wb @ C).todense())
        diag = Wb.diagonal()
        for i, h in enumerate(bub):
            row = BC[i].copy()
            row[ci[cl[p][h]]] -= diag[i]
            s = row.sum()
            top = [j for j in np.argsort(-row)[:N_LIENS] if row[j] > 0]
            if ci[cl[p][h]] not in top:
                top.append(ci[cl[p][h]])
            liens[(p, h)] = [(ids[j], float(row[j] / s)) if s > 0 else (ids[j], 0.0) for j in top]
        CC = (C.T @ Wb @ C).toarray()
        np.fill_diagonal(CC, 0)
        for a, c in enumerate(ids):
            s = CC[a].sum()
            if s > 0:
                vois[(c, p)] = [(ids[int(b)], float(CC[a, b] / s)) for b in np.argsort(-CC[a])[:N_VOISINS] if CC[a, b] > 0]

    # ---- clusters, décennie par décennie ----
    clusters = sorted({c for c, _ in voc})
    cd_rows, ev = [], {}
    for c in clusters:
        e = collections.defaultdict(lambda: [None] * NP)
        prevV, prevB = None, None
        for k, p in enumerate(PERIODS):
            V, bs = voc.get((c, p)), mem_b.get((c, p), set())
            e["n"][k] = len(bs)
            if V is None:
                prevV, prevB = None, None
                continue
            e["dens"][k] = coh[(c, p)]
            inw = outw = inb = outb = []
            if prevV is not None:
                allw = V.keys() | prevV.keys()
                e["ren"][k] = 1 - len(V.keys() & prevV.keys()) / len(allw)
                e["renw"][k] = 1 - sum(min(V[w], prevV[w]) for w in allw) / sum(max(V[w], prevV[w]) for w in allw)
                core, corep = {w for w in V if V[w] >= 2}, {w for w in prevV if prevV[w] >= 2}
                e["renc"][k] = 1 - len(core & corep) / len(core | corep) if core | corep else None
                e["stab"][k] = len(bs & prevB) / len(prevB) if prevB else None
                inw = [(w, V[w]) for w in sorted((w for w in V if w not in prevV), key=lambda w: (-V[w], w))[:N_MOTS]]
                outw = [(w, prevV[w]) for w in sorted((w for w in prevV if w not in V), key=lambda w: (-prevV[w], w))[:N_MOTS]]
                inb, outb = sorted(bs - prevB), sorted(prevB - bs)
            hs = sorted(bs, key=lambda h: -cent[(p, h)])
            mc = sorted(V, key=lambda w: (-V[w], w))
            cd_rows.append({
                "period": p, "cluster": c, "n_bulles": len(bs), "densite": fnum(coh[(c, p)]),
                "stabilite": fnum(e["stab"][k]), "renouvellement_coeur": fnum(e["renc"][k]),
                "renouvellement": fnum(e["ren"][k]), "renouvellement_pondere": fnum(e["renw"][k]),
                "hubs": "|".join(f"{h} ({cent[(p, h)]:.3f})" for h in hs[:N_HUBS]),
                "mots_caracteristiques": "|".join(f"{w} ({V[w]})" for w in mc[:N_MOTS]), "n_mots": len(V),
                "mots_entrants": "|".join(f"{w} ({n})" for w, n in inw),
                "mots_sortants": "|".join(f"{w} ({n})" for w, n in outw),
                "bulles_entrees": "|".join(inb), "bulles_sorties": "|".join(outb),
                "clusters_voisins": "|".join(f"{v}:{s:.4f}" for v, s in vois.get((c, p), [])),
                "bulles": "|".join(hs)})
            prevV, prevB = V, bs
        ev[c] = e

    # ---- clusters sur le siècle ----
    cs_rows = []
    for c in clusters:
        e = ev[c]
        pres = [k for k in range(NP) if e["n"][k]]
        first, last = pres[0], pres[-1]
        hubcount = collections.Counter()
        for k in pres:
            p = PERIODS[k]
            hubcount.update(sorted(mem_b[(c, p)], key=lambda h: -cent[(p, h)])[:N_HUBS])
        dens = [e["dens"][k] for k in pres]
        cs_rows.append({
            "cluster": c, "hubs_recurrents": "|".join(f"{h} ({n})" for h, n in hubcount.most_common(N_HUBS)),
            "n_decennies": len(pres), "premiere": PERIODS[first], "derniere": PERIODS[last],
            "nouveau": int(linked and first > 0), "disparu": int(linked and last < NP - 1),
            "intermittent": int(len(pres) < last - first + 1),
            "taille_moyenne": round(statistics.mean(e["n"][k] for k in pres), 1), "taille_max": max(e["n"]),
            "tailles": "|".join(map(str, e["n"])),
            "densite": fnum(mean(dens)), "densite_debut": fnum(dens[0]), "densite_fin": fnum(dens[-1]),
            "densites": "|".join("" if x is None else f"{x:.4f}" for x in e["dens"]),
            "stabilite": fnum(mean(e["stab"])), "stabilites": "|".join("" if x is None else f"{x:.4f}" for x in e["stab"]),
            "renouvellement_coeur": fnum(mean(e["renc"])), "renouvellement": fnum(mean(e["ren"])),
            "renouvellement_pondere": fnum(mean(e["renw"])),
            "renouvellements_coeur": "|".join("" if x is None else f"{x:.4f}" for x in e["renc"]),
            "renouvellements": "|".join("" if x is None else f"{x:.4f}" for x in e["ren"]),
            "renouvellements_ponderes": "|".join("" if x is None else f"{x:.4f}" for x in e["renw"])})

    # ---- bulles, décennie par décennie et sur le siècle ----
    bd_rows, bs_rows = [], []
    for p in PERIODS:
        for h in sorted(members[p]):
            c = cl[p][h]
            own = next((s for x, s in liens[(p, h)] if x == c), 0.0)
            bd_rows.append({"period": p, "bulle": h, "cluster": c, "centralite": fnum(cent[(p, h)]),
                            "rang_dans_cluster": rank[(p, h)], "n_bulles_cluster": size[(c, p)],
                            "part_liens_cluster": fnum(own),
                            "liens": "|".join(f"{x}:{s:.4f}" for x, s in liens[(p, h)])})
    for h in hubs:
        seq = [cl[p].get(h) for p in PERIODS]
        pairs = [(a, b) for a, b in zip(seq, seq[1:]) if a is not None and b is not None]
        chg = [(PERIODS[k + 1], a, b) for k, (a, b) in enumerate(zip(seq, seq[1:]))
               if a is not None and b is not None and a != b]
        pres = [p for p in PERIODS if h in cl[p]]
        cents = [cent[(p, h)] for p in pres]
        hub3 = sum(1 for p in pres if rank[(p, h)] <= 3 and size[(cl[p][h], p)] >= 10)
        main_c = collections.Counter(x for x in seq if x is not None).most_common(1)[0][0]
        bs_rows.append({
            "bulle": h, "clusters": "|".join("" if x is None else str(x) for x in seq),
            "n_changements": len(chg) if linked else "", "n_clusters_distincts": len({x for x in seq if x is not None}) if linked else "",
            "stabilite": fnum(1 - len(chg) / len(pairs)) if linked and pairs else "",
            "cluster_principal": main_c if linked else "",
            "centralite": fnum(mean(cents)), "centralites": "|".join("" if h not in cl[p] else f"{cent[(p, h)]:.4f}" for p in PERIODS),
            "rang_moyen": round(statistics.mean(rank[(p, h)] for p in pres), 1), "hub_top3": hub3,
            "changements": "|".join(f"{p}:{a}>{b}" for p, a, b in chg) if linked else ""})

    # ---- macro ----
    mac_rows = []
    prev_cl, prev_ids = None, None
    for k, p in enumerate(PERIODS):
        big = [c for c in clusters if (c, p) in size and size[(c, p)] >= 3]
        sizes = sorted((size[(c, p)] for c in clusters if (c, p) in size), reverse=True)
        w_mean = lambda key: (sum(size[(c, p)] * ev[c][key][k] for c in big if ev[c][key][k] is not None)
                              / max(1, sum(size[(c, p)] for c in big if ev[c][key][k] is not None))) if big else None
        stab = None
        if linked and prev_cl is not None:
            common = [h for h in cl[p] if h in prev_cl]
            stab = sum(cl[p][h] == prev_cl[h] for h in common) / len(common) if common else None
        ids = set(big)
        has_prev = linked and prev_ids is not None
        mac_rows.append({
            "period": p, "n_clusters": len(sizes), "n_clusters_3_et_plus": len(big),
            "n_seules": sum(1 for s in sizes if s == 1), "plus_gros": sizes[0] if sizes else 0,
            "part_plus_gros": fnum(sizes[0] / sum(sizes) if sizes else None),
            "densite": fnum(w_mean("dens")), "stabilite": fnum(stab),
            "renouvellement_coeur": fnum(w_mean("renc")) if has_prev else "",
            "renouvellement": fnum(w_mean("ren")) if has_prev else "",
            "renouvellement_pondere": fnum(w_mean("renw")) if has_prev else "",
            "naissances": len(ids - prev_ids) if has_prev else "", "disparitions": len(prev_ids - ids) if has_prev else ""})
        prev_cl, prev_ids = cl[p], ids

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "clusters_decennies.csv", cd_rows)
    write_csv(out / "clusters_siecle.csv", sorted(cs_rows, key=lambda x: -x["taille_max"]))
    write_csv(out / "bulles_decennies.csv", bd_rows)
    write_csv(out / "bulles_siecle.csv", bs_rows)
    write_csv(out / "macro.csv", mac_rows)
    return mac_rows, cs_rows, bs_rows


def traiter(modele, base, args):
    """Un modèle : des bulles aux clusters, pour toute la grille de réglages."""
    src = base / "1_bulles" / "membres.csv"
    root = chemins.verifier_ecriture(base / "2_clusters")
    effaces = sources.effacer_aval(modele, args.sous_corpus, args.k, depuis=2)
    root.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "etape_2.log")
    for d in effaces:
        log.info(f"ancienne version effacée : {d}")
    log.info("=" * 70)
    log.info(f"ÉTAPE 2 — DES BULLES AUX CLUSTERS (INFOMAP) — {sources.LIBELLES[modele]}")
    log.info("=" * 70)
    log.info(f"Bulles : {src}\nSortie : {root}\nmembres : {args.membres} | temps de Markov : {args.markov} | "
             f"r : {args.r} | {args.essais} essais")
    t0 = time.time()

    ranked = {p: collections.defaultdict(list) for p in PERIODS}
    for row in csv.DictReader(open(src, encoding="utf-8")):
        if row["period"] in ranked:
            ranked[row["period"]][row["bulle"]].append((int(row["rang"]), row["membre"]))
    hubs = sorted({h for p in PERIODS for h in ranked[p]})
    log.info(f"{len(hubs):,} bulles")

    resume = []
    for m in args.membres:
        members = {p: {h: {w for _, w in sorted(l)[:m]} | {h} for h, l in ranked[p].items()} for p in PERIODS}
        vocab = sorted({w for p in PERIODS for ws in members[p].values() for w in ws})
        word_id = {w: i for i, w in enumerate(vocab)}
        for t in args.markov:
            for r in args.r:
                name = f"m{m}_t{t:g}_r{r:g}"
                t1 = time.time()
                mac, cs, bs = analyse(members, hubs, word_id, m, t, r, args.essais, root / name)
                for row in mac:
                    resume.append({"reglage": name, "membres": m, "markov": t, "r": r, **row})
                f = lambda v: "   – " if v in ("", None) else f"{100 * v:4.1f}%"
                log.info(f"\n{name} : {m} membres, t = {t:g}, " + (f"décennies reliées (r = {r:g})" if r else "décennies seules")
                         + f" [{time.time() - t1:.0f}s]")
                log.info(f"  {'décennie':<10} {'clusters':>8} {'≥ 3':>5} {'seules':>6} {'plus gros':>9} {'densité':>8} "
                         f"{'stabilité':>9} {'renouv. cœur':>12}")
                for row in mac:
                    log.info(f"  {row['period']:<10} {row['n_clusters']:>8} {row['n_clusters_3_et_plus']:>5} {row['n_seules']:>6} "
                             f"{row['plus_gros']:>9} {row['densite'] if row['densite'] != '' else '–':>8} "
                             f"{f(row['stabilite']):>9} {f(row['renouvellement_coeur']):>12}")
                big = [x for x in cs if x["taille_max"] >= 3]
                if r:
                    log.info(f"  {len(cs)} clusters sur le siècle, {sum(1 for x in big if x['n_decennies'] == NP)} présents "
                             f"dans les {NP} décennies, {sum(x['nouveau'] for x in big)} nouveaux, {sum(x['disparu'] for x in big)} disparus "
                             f"| bulles qui changent au moins une fois : {sum(1 for x in bs if x['n_changements'])}")
                    for x in sorted(big, key=lambda x: -x["taille_max"])[:6]:
                        log.info(f"      #{x['cluster']:<4} {x['tailles'].replace('|', ' ')} | "
                                 + ", ".join(h.split(" (")[0] for h in x["hubs_recurrents"].split("|")[:6]))

    write_csv(root / "resume.csv", resume)
    log.info(f"\n{'─' * 70}\nRÉSUMÉ PAR RÉGLAGE (moyenne des décennies, clusters d'au moins 3 bulles)")
    log.info(f"  {'réglage':<16} {'clusters':>8} {'≥ 3':>5} {'seules':>6} {'plus gros':>9} {'densité':>8} {'stabilité':>9} {'renouv. cœur':>12}")
    for name in dict.fromkeys(x["reglage"] for x in resume):
        rs = [x for x in resume if x["reglage"] == name]
        mv = lambda k: mean([float(x[k]) for x in rs if x[k] not in ("", None)])
        f = lambda v, pc=True: "   –" if v is None else (f"{100 * v:5.1f} %" if pc else f"{v:.3f}")
        log.info(f"  {name:<16} {mv('n_clusters'):>8.0f} {mv('n_clusters_3_et_plus'):>5.0f} {mv('n_seules'):>6.0f} "
                 f"{f(mv('part_plus_gros')):>9} {f(mv('densite'), False):>8} {f(mv('stabilite')):>9} {f(mv('renouvellement_coeur')):>12}")
    log.info(f"\n✓ TERMINÉ en {(time.time() - t0) / 60:.1f} min — sorties dans {root}")




def main():
    ap = argparse.ArgumentParser()
    sources.ajouter_arguments(ap)
    ap.add_argument("--membres", type=int, nargs="+", default=[20, 10])
    ap.add_argument("--markov", type=float, nargs="+", default=[1.0, 0.85, 0.7])
    ap.add_argument("--r", type=float, nargs="+", default=[0.0, 0.05, 0.15, 0.3])
    ap.add_argument("--essais", type=int, default=5, help="essais d'Infomap (le meilleur est gardé)")
    args = ap.parse_args()
    global PERIODS, NP
    PERIODS = sources.appliquer(args)
    NP = len(PERIODS)
    try:
        import infomap  # noqa: F401
    except ImportError:
        raise SystemExit("infomap manquant : pip install infomap")
    faits = []
    for modele in args.modeles:
        base = sources.sortie(modele, args.sous_corpus, args.k)
        if not (base / "1_bulles" / "membres.csv").exists():
            print(f"\n✗ {sources.LIBELLES[modele]} : {base / '1_bulles'} introuvable — lancer d'abord l'étape 1")
            continue
        traiter(modele, base, args)
        faits.append(modele)
    print(f"\nÉtape 2 faite pour : {', '.join(faits) or 'aucun modèle'}")


if __name__ == "__main__":
    main()