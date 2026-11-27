"""
ENTRAÎNEMENT ÉQUILIBRÉ — ÉTAPE T0 : BUDGET DE TOKENS PAR PÉRIODE ET PAR GENRE
======================================================================
Lecture seule. Compte, pour chaque couple (période, macro-genre), le nombre
d'œuvres et le nombre de TOKENS D'ENTRAÎNEMENT (même tokenisation que
Word2Vec : corpus_common.RE_MOTS + strip_elision, mots >= 3 lettres), à partir
des œuvres listées dans corpus/manifest.csv.

But : savoir quelle taille d'échantillon équilibré est possible avant de
décider des quotas (par période, par genre, ou les deux).

Le journal affiche :
  A. la matrice périodes x genres (millions de tokens) ;
  B. la part de chaque genre dans chaque période (%) ;
  C. le budget possible selon la règle d'équilibrage :
       - une taille commune à toutes les périodes (la plus petite période) ;
       - un quota par genre égal au minimum du genre sur les périodes
         (budget total par période = somme de ces minimums) ;
       - le même calcul en ignorant les genres trop rares.

Entrées (config.py du pipeline principal) : corpus/manifest.csv, œuvres de
corpus/by_work/.
Sortie : corpus_pipeline2/budget_tokens/tokens_par_periode_genre.csv (une ligne par
couple) et budget.log. Les sorties précédentes sont supprimées à chaque lancement.

Usage :
    python3 pipeline_2/step_t0_budget_tokens_genre.py [--workers 8] [--out-dir ...]
"""

import argparse
import csv
import logging
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

PIPELINE_CODE_DIR_DEFAULT = Path("/data/corpora/mdejurquet/Simplified_pipeline_ahead_of_their_time")
_ici = Path(__file__).resolve().parent
_candidats = [_ici, _ici.parent, PIPELINE_CODE_DIR_DEFAULT,
              PIPELINE_CODE_DIR_DEFAULT / "preparation_corpus",
              PIPELINE_CODE_DIR_DEFAULT / "pipeline_principale"]
if os.environ.get("PIPELINE_CODE_DIR"):
    _candidats.insert(0, Path(os.environ["PIPELINE_CODE_DIR"]))
_found = [c for c in _candidats if (c / "config.py").exists() or (c / "corpus_common.py").exists()]
if not any((c / "config.py").exists() for c in _found) or not any((c / "corpus_common.py").exists() for c in _found):
    sys.exit("config.py ou corpus_common.py introuvable (cherchés dans : " + ", ".join(map(str, _candidats)) +
             "). Définir PIPELINE_CODE_DIR=<dossier>.")
for _c in reversed(_found):
    sys.path.insert(0, str(_c))
import config
from corpus_common import RE_MOTS, strip_elision

# Pipeline alternative (équilibrage) : ses sorties vont dans corpus_pipeline2/, à la racine du projet,
# à côté de corpus/ (qui n'est lu qu'en lecture seule).
PIPELINE2_OUT = config.PROJECT_DIR / "corpus_pipeline2"
OUT_DIR_DEFAULT = PIPELINE2_OUT / "budget_tokens"
GENRE_RARE_PART = 0.5      # un genre est « rare » si son minimum est < 0,5 % de la plus petite période

log = logging.getLogger("budget")


def setup_logging(path: Path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)


def count_tokens(path: str) -> int:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=config.MANIFEST_CSV)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokens_par_periode_genre.csv", "budget.log"):
        (args.out_dir / name).unlink(missing_ok=True)
    setup_logging(args.out_dir / "budget.log")
    t0 = time.time()

    with args.manifest.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["period"] in config.PERIODS]
    log.info(f"BUDGET DE TOKENS — {len(rows):,} œuvres dans {args.manifest}")
    paths = [work_path(r) for r in rows]
    with Pool(args.workers) as pool:
        counts = []
        for i, c in enumerate(pool.imap(count_tokens, paths, chunksize=20), 1):
            counts.append(c)
            if i % 1000 == 0:
                log.info(f"  {i:,}/{len(rows):,} œuvres comptées ({(time.time() - t0) / 60:.1f} min)")
    missing = [p for p, c in zip(paths, counts) if c < 0]
    if missing:
        log.warning(f"  {len(missing):,} œuvres illisibles ignorées (ex. : {missing[:3]})")

    tok = defaultdict(int)
    nw = defaultdict(int)
    for r, c in zip(rows, counts):
        if c < 0:
            continue
        tok[(r["period"], r["macro_genre"])] += c
        nw[(r["period"], r["macro_genre"])] += 1
    periods = [p for p in config.PERIODS if any(k[0] == p for k in tok)]
    genres = sorted({k[1] for k in tok})

    with (args.out_dir / "tokens_par_periode_genre.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "macro_genre", "n_works", "n_tokens"])
        for p in periods:
            for g in genres:
                if (p, g) in tok:
                    w.writerow([p, g, nw[(p, g)], tok[(p, g)]])

    tot_p = {p: sum(tok.get((p, g), 0) for g in genres) for p in periods}
    gshort = {g: g[:11] for g in genres}

    def table(title, cell, fmt, total=None):
        log.info("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
        log.info(f"{'période':<11}" + "".join(f"{gshort[g]:>12}" for g in genres) + (f"{'TOTAL':>10}" if total else ""))
        for p in periods:
            log.info(f"{p:<11}" + "".join(f"{fmt(cell(p, g)):>12}" for g in genres) +
                     (f"{total(p):>10}" if total else ""))

    table("A. Tokens d'entraînement par période et par genre (millions)",
          lambda p, g: tok.get((p, g), 0) / 1e6, lambda v: f"{v:.2f}" if v else "—",
          lambda p: f"{tot_p[p] / 1e6:.1f}")
    table("A'. Nombre d'œuvres", lambda p, g: nw.get((p, g), 0), lambda v: str(v) if v else "—",
          lambda p: str(sum(nw.get((p, g), 0) for g in genres)))
    table("B. Part de chaque genre dans la période (%)",
          lambda p, g: 100 * tok.get((p, g), 0) / tot_p[p], lambda v: f"{v:.1f}" if v else "—")

    log.info("\n" + "=" * 70 + "\nC. Budget possible selon la règle d'équilibrage\n" + "=" * 70)
    p_min = min(periods, key=lambda p: tot_p[p])
    log.info(f"  1. Même taille pour toutes les périodes : {tot_p[p_min] / 1e6:.1f} M tokens ({p_min}, la plus petite)")
    for p in periods:
        log.info(f"       {p} : on garde {100 * tot_p[p_min] / tot_p[p]:.0f} % de la période")
    mins = {g: min(tok.get((p, g), 0) for p in periods) for g in genres}
    argmin = {g: min(periods, key=lambda p: tok.get((p, g), 0)) for g in genres}
    log.info("\n  2. Même quota de tokens par genre dans chaque période (= minimum du genre sur les périodes) :")
    for g in sorted(genres, key=lambda g: -mins[g]):
        log.info(f"       {g:<28} minimum {mins[g] / 1e6:>7.2f} M  (période limitante : {argmin[g]})")
    log.info(f"     budget total par période : {sum(mins.values()) / 1e6:.2f} M tokens "
             f"(contre {tot_p[p_min] / 1e6:.1f} M pour la règle 1)")
    seuil = GENRE_RARE_PART / 100 * tot_p[p_min]
    gardes = [g for g in genres if mins[g] >= seuil]
    log.info(f"\n  3. En ignorant les genres dont le minimum est < {GENRE_RARE_PART} % de {p_min} "
             f"({len(genres) - len(gardes)} genres écartés : {', '.join(g for g in genres if g not in gardes) or 'aucun'}) :")
    log.info(f"     budget total par période : {sum(mins[g] for g in gardes) / 1e6:.2f} M tokens, "
             f"{len(gardes)} genres")
    log.info("\n  Lecture : si le budget de la règle 2 est très inférieur à celui de la règle 1, équilibrer parfaitement "
             "les genres oblige à jeter beaucoup de texte ; on peut alors fixer des parts cibles (ex. moyenne des périodes) "
             "plutôt que des quotas égaux.")
    log.info(f"\n✓ TERMINÉ en {(time.time() - t0) / 60:.1f} min — tokens_par_periode_genre.csv dans {args.out_dir}")


if __name__ == "__main__":
    main()