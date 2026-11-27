"""
ÉTAPE 3 — LES PAGES WEB
======================================================================
Exporte les résultats des étapes 1 et 2 en fichiers légers (JSON) et copie les
pages, pour une consultation dans le navigateur avec UN SEUL serveur :

    index.html      accueil, liens vers les trois pages
    graphe.html     carte des clusters de bulles, curseur des décennies, fiche d'une
                    bulle (membres colorés par stabilité), évolution d'un cluster
    resultats.html  tableaux triables des clusters et des bulles, filtres par décennie
                    et par statut (nouveaux, disparus…), fiche détaillée d'une bulle
    macro.html      courbes de densité, stabilité et renouvellement, décennie par
                    décennie, pour les bulles et pour les clusters

Les 5 modèles ont chacun leurs données (data/<modèle>_B_s<k>_k<K>/) ; les pages permettent de
choisir le modèle, sans jamais mélanger leurs résultats.

Entrées (lecture seule) : corpus/pipeline_bulles/<modèle>_B_s<k>_k<K>/1_bulles/ et 2_clusters/
Sortie : corpus/pipeline_bulles/web/   (pages, data/sources.json, data/<modèle>…/)

Usage :
    python3 pipeline_bulles/etape_3_web.py
Puis, pour voir les pages :
    cd corpus/pipeline_bulles/web && python3 -m http.server 8769 --bind 127.0.0.1
    tunnel : ssh -N -L 28770:127.0.0.1:8769 mdejurquet@134.157.57.238
    → http://127.0.0.1:28770/
"""
import argparse
import collections
import csv
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chemins  # noqa: E402
import sources  # noqa: E402

PERIODS = list(chemins.PERIODS)
NP = len(PERIODS)
CLASSES = ["stable", "proche", "neutre", "instable"]
PAGES = ["index.html", "graphe.html", "resultats.html", "macro.html"]
N_PROCHES = 8


def rd(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def num(x):
    return None if x in ("", None) else float(x)


def nums(s):
    return [num(x) for x in s.split("|")] if s != "" else []


def pairs(s, sep=" ("):
    """"mot (12)|mot (3)" -> [["mot", 12.0], ...]"""
    out = []
    for x in s.split("|"):
        if x:
            w, v = x.rsplit(sep, 1)
            out.append([w, float(v.rstrip(")"))])
    return out


def cpairs(s):
    """"12:0.4|3:0.1" -> [[12, 0.4], ...]"""
    return [[int(a), round(float(b), 4)] for a, b in (x.split(":") for x in s.split("|") if x)]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def traiter(modele, base, data):
    """Un modèle : ses données dans data/<modèle>_B_s<k>_k<K>/ du site commun."""
    t0 = time.time()
    b1, b2 = base / "1_bulles", base / "2_clusters"
    data = chemins.verifier_ecriture(data)
    if data.exists():
        shutil.rmtree(data)                      # données d'un ancien passage de ce modèle
        print(f"  ancienne version effacée : {data}")
    data.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {sources.LIBELLES[modele]} : {base} → {data}")

    vocab = {}

    def vid(w):
        if w not in vocab:
            vocab[w] = len(vocab)
        return vocab[w]

    # ---------------------------------------------------------------- étape 1 : bulles
    ranked = {p: collections.defaultdict(list) for p in PERIODS}
    for r in rd(b1 / "membres.csv"):
        ranked[r["period"]][r["bulle"]].append((int(r["rang"]), r["membre"], CLASSES.index(r["classe_stabilite"]),
                                                round(100 * float(r["part_dans_bulle"]))))
    hubs = sorted({h for p in PERIODS for h in ranked[p]})
    for h in hubs:
        vid(h)
    for p in PERIODS:
        dump(data / "membres" / f"{p}.json",
             {vid(h): [[vid(w), c, pt] for _, w, c, pt in sorted(l)] for h, l in ranked[p].items()})
    b1rows = collections.defaultdict(dict)
    for r in rd(b1 / "bulles.csv"):
        b1rows[r["bulle"]][r["period"]] = r
    bulles = {}
    for r in rd(b1 / "siecle.csv"):
        h = r["bulle"]
        per = [b1rows[h].get(p, {}) for p in PERIODS]
        bulles[h] = {
            "densite": num(r["densite"]), "stabilite": num(r["stabilite"]), "renouvellement": num(r["renouvellement"]),
            "z": num(r["z_renouvellement"]), "n_voisins": int(r["n_voisins_distincts"]),
            "classes": [int(r[f"n_{c}"]) for c in CLASSES],
            "densites": [num(x.get("densite", "")) for x in per], "stabilites": [num(x.get("stabilite", "")) for x in per],
            "renouvellements": [num(x.get("renouvellement", "")) for x in per], "zs": [num(x.get("z_renouvellement", "")) for x in per]}
    dump(data / "bulles.json", bulles)
    mac1 = rd(b1 / "macro.csv")
    print(f"  étape 1 : {len(hubs)} bulles")

    # ---------------------------------------------------------------- étape 2 : réglages
    reglages, macro_regs = [], []
    for d in sorted(b2.iterdir()):
        mt = re.fullmatch(r"m(\d+)_t([\d.]+)_r([\d.]+)", d.name)
        if not mt or not (d / "bulles_decennies.csv").exists():
            continue
        name, m, t, r = d.name, int(mt.group(1)), float(mt.group(2)), float(mt.group(3))
        linked = r > 0
        sd = data / name
        cs = rd(d / "clusters_siecle.csv")
        cd = collections.defaultdict(dict)
        for x in rd(d / "clusters_decennies.csv"):
            cd[x["period"]][int(x["cluster"])] = x
        bd = collections.defaultdict(dict)
        for x in rd(d / "bulles_decennies.csv"):
            bd[x["period"]][x["bulle"]] = x
        bs = rd(d / "bulles_siecle.csv")
        hubfreq = {x["bulle"]: int(x["hub_top3"]) for x in bs}
        lin = {}
        if linked:
            for x in cs:
                lin[int(x["cluster"])] = {"tailles": [int(v) for v in x["tailles"].split("|")],
                                          "hubs": [[vid(w), int(n)] for w, n in pairs(x["hubs_recurrents"])]}

        # une décennie : bulles, membres reliés, bulles proches, clusters
        for p in PERIODS:
            hs = sorted(bd[p])
            if not hs:
                continue
            mem = []
            for h in hs:
                ws = [w for _, w, _, _ in sorted(ranked[p][h])[:m]]
                mem.append(([h] if h not in ws else []) + ws)
            words = sorted({w for ws in mem for w in ws})
            wi = {w: i for i, w in enumerate(words)}
            rows = [i for i, ws in enumerate(mem) for _ in ws]
            cols = [wi[w] for ws in mem for w in ws]
            M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(hs), len(words)))
            dw = np.asarray(M.sum(axis=0)).ravel()
            W = (M @ sparse.diags(1.0 / dw) @ M.T).toarray()
            np.fill_diagonal(W, 0)
            top = np.argsort(-W, axis=1)[:, :N_PROCHES]
            cc = []
            for c, x in cd[p].items():
                cc += [[c, v, s] for v, s in cpairs(x["clusters_voisins"])[:5]]
            dump(sd / f"{p}.json", {
                "reglage": name, "period": p,
                "b": [[vid(h), int(bd[p][h]["cluster"]), float(bd[p][h]["centralite"]), int(bd[p][h]["rang_dans_cluster"]),
                       hubfreq.get(h, 0)] for h in hs],
                "mem": [[vid(w) for w in ws] for ws in mem],
                "v": [[[int(j), round(float(W[i, j]), 3)] for j in top[i] if W[i, j] > 0] for i in range(len(hs))],
                "cl": [{"id": c, "n": int(x["n_bulles"]), "cent": float(x["densite"]), "nm": int(x["n_mots"]),
                        "mots": [[vid(w), int(n)] for w, n in pairs(x["mots_caracteristiques"])],
                        **({"lin": lin[c]} if c in lin else {})} for c, x in sorted(cd[p].items())],
                "cc": cc})

        mac = rd(d / "macro.csv")
        col = lambda k: [num(x[k]) for x in mac]
        macro_regs.append({"nom": name, "m": m, "t": t, "r": r, "ren": col("renouvellement"),
                           "renw": col("renouvellement_pondere"), "renc": col("renouvellement_coeur"),
                           "dens": col("densite"), "stab": col("stabilite"), "ncl": col("n_clusters_3_et_plus"),
                           "nais": col("naissances"), "disp": col("disparitions"), "seules": col("n_seules"),
                           "gros": col("part_plus_gros")})
        hub_freq_top = sorted(((h, n) for h, n in hubfreq.items() if n), key=lambda x: -x[1])[:60]
        reglages.append({"nom": name, "m": m, "t": t, "r": r, "hubs_frequents": [[vid(h), n] for h, n in hub_freq_top]})

        if linked:
            # évolution des clusters (graphe) et résultats (tableaux)
            ev = {}
            ranks = collections.defaultdict(lambda: collections.defaultdict(lambda: [None] * NP))
            for k, p in enumerate(PERIODS):
                for h, x in bd[p].items():
                    ranks[int(x["cluster"])][h][k] = int(x["rang_dans_cluster"])
            for x in cs:
                c = int(x["cluster"])
                rows_c = [cd[p].get(c) for p in PERIODS]
                g = lambda k, f=num: [None if y is None else f(y[k]) for y in rows_c]
                ev[c] = {"n": [int(v) for v in x["tailles"].split("|")], "coh": g("densite"), "ren": g("renouvellement"),
                         "renw": g("renouvellement_pondere"), "renc": g("renouvellement_coeur"), "stab": g("stabilite"),
                         "in_w": g("mots_entrants", pairs), "out_w": g("mots_sortants", pairs),
                         "in_b": g("bulles_entrees", lambda s: [w for w in s.split("|") if w]),
                         "out_b": g("bulles_sorties", lambda s: [w for w in s.split("|") if w]),
                         "vois": g("clusters_voisins", cpairs), "ranks": dict(ranks[c])}
            dump(sd / "evolution.json", {"periods": PERIODS, "clusters": ev,
                                         "siecle": [{"periode": p, "renouvellement": a, "renouvellement_coeur": b, "renouvellement_pondere": w}
                                                    for p, a, b, w in zip(PERIODS, col("renouvellement"), col("renouvellement_coeur"),
                                                                          col("renouvellement_pondere"))]})
            hubs_c = {int(x["cluster"]): [w for w, _ in pairs(x["hubs_recurrents"])] for x in cs}
            dump(sd / "resultats.json", {
                "reglage": name, "periods": PERIODS,
                "clusters": [{"cluster": int(x["cluster"]), "hubs": hubs_c[int(x["cluster"])][:8], "n_decennies": int(x["n_decennies"]),
                              "premiere": x["premiere"], "derniere": x["derniere"], "nouveau": int(x["nouveau"]),
                              "disparu": int(x["disparu"]), "intermittent": int(x["intermittent"]),
                              "taille_moyenne": float(x["taille_moyenne"]), "taille_max": int(x["taille_max"]),
                              "tailles": [int(v) for v in x["tailles"].split("|")],
                              **{k: num(x[k]) for k in ["densite", "densite_debut", "densite_fin", "stabilite", "renouvellement",
                                                        "renouvellement_coeur", "renouvellement_pondere"]},
                              **{k: nums(x[k]) for k in ["densites", "stabilites", "renouvellements", "renouvellements_coeur",
                                                         "renouvellements_ponderes"]}} for x in cs],
                "bulles": [{"bulle": x["bulle"], "clusters": [None if v == "" else int(v) for v in x["clusters"].split("|")],
                            "n_changements": int(x["n_changements"]), "n_clusters_distincts": int(x["n_clusters_distincts"]),
                            "stabilite": num(x["stabilite"]), "cluster_principal": int(x["cluster_principal"]),
                            "hubs_cluster_principal": hubs_c.get(int(x["cluster_principal"]), [])[:3],
                            "centralite": num(x["centralite"]), "centralites": nums(x["centralites"]),
                            "rang_moyen": float(x["rang_moyen"]), "hub_top3": int(x["hub_top3"]),
                            "changements": [[a.split(":")[0], int(a.split(":")[1].split(">")[0]), int(a.split(">")[1])]
                                            for a in x["changements"].split("|") if a]} for x in bs]})
            dump(sd / "liens_bulles.json", {h: [cpairs(bd[p][h]["liens"]) if h in bd[p] else None for p in PERIODS] for h in hubs})
        mo = sum(f.stat().st_size for f in sd.glob("*.json")) / 1e6
        print(f"  {name} : {mo:.1f} Mo")

    if not reglages:
        print(f"  ! aucun réglage dans {b2} : lancer l'étape 2")
        return False
    dump(data / "macro.json", {"source": sources.LIBELLES[modele], "periods": PERIODS,
                               "bulles": {k: [num(x[k]) for x in mac1] for k in ["densite", "stabilite", "renouvellement",
                                                                                 "renouvellement_tous_les_mots", "z_renouvellement_moyen"]},
                               "reglages": macro_regs})
    dump(data / "index.json", {"source": sources.LIBELLES[modele], "periods": PERIODS, "classes": CLASSES, "reglages": reglages,
                               "mots": [w for w, _ in sorted(vocab.items(), key=lambda x: x[1])]})
    print(f"  ✓ {time.time() - t0:.0f} s")
    return True


def main():
    ap = argparse.ArgumentParser()
    sources.ajouter_arguments(ap)
    args = ap.parse_args()
    global PERIODS, NP
    PERIODS = sources.appliquer(args)
    NP = len(PERIODS)
    site = chemins.verifier_ecriture(sources.WEB)
    (site / "data").mkdir(parents=True, exist_ok=True)
    for modele in args.modeles:
        base = sources.sortie(modele, args.sous_corpus, args.k)
        if not (base / "1_bulles" / "membres.csv").exists() or not (base / "2_clusters").is_dir():
            print(f"\n✗ {sources.LIBELLES[modele]} : lancer d'abord les étapes 1 et 2 ({base})")
            continue
        traiter(modele, base, site / "data" / sources.nom(modele, args.sous_corpus, args.k))
    # liste des modèles disponibles sur le site (tous les passages, pas seulement celui-ci)
    dispo = sources.ecrire_sources()
    web = Path(__file__).resolve().parent / "web"
    for pg in PAGES:
        if (web / pg).exists():
            shutil.copy(web / pg, site / pg)
        else:
            print(f"  ! {pg} introuvable dans {web}")
    print(f"\n✓ site : {site} — modèles disponibles : {', '.join(x['libelle'] for x in dispo) or 'aucun'}\n"
          f"  cd {site} && python3 -m http.server 8769 --bind 127.0.0.1")


if __name__ == "__main__":
    main()