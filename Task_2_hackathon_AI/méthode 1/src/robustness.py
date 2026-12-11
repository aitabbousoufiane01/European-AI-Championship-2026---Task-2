"""Validation honnête de la méthode sur les ref-* : régler le seuil sur une partie, mesurer sur l'autre.

Problème traité : run.py ref règle le seuil tau sur les ref-* puis mesure le MCC sur les MÊMES
endpoints, avec les MÊMES réponses. Un score parfait y est donc peu informatif.

Ici, à chaque essai :
  1. on tire K prompts par catégorie pour le jeu A (réglage) et K AUTRES prompts par catégorie
     pour le jeu B (test) ; on garde R réponses par (endpoint, prompt) dans chacun ;
  2. on règle tau sur A (comme run.py ref) ;
  3. on applique ce tau à B, sans le retoucher, et on mesure le MCC modèle ;
  4. pour comparaison, on règle aussi tau sur B lui-même (optimiste, c'est ce que fait run.py).
On répète T fois avec des tirages différents et on résume la distribution des MCC.

Le plan (K prompts par catégorie, R répétitions) peut reproduire celui prévu pour les ep-* :
le MCC fluctue davantage avec peu de prompts, et c'est cela qu'il faut voir avant de dépenser le budget.

Exemples :
    python src/robustness.py --answers data/pool_answers.jsonl --truth data/practice_answers.csv
    python src/robustness.py --answers data/pool_answers.jsonl --truth data/practice_answers.csv \\
        --per-cat 3 --repeats 4 --trials 30 --kernels hamming,ngram --summaries mean,max

Note : tau dépend du nombre de réponses (z croît avec n). Un tau trouvé ici n'est valable pour les
ep-* que si le plan (K, R, nombre de catégories) est le même.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from dataclasses import replace

import numpy as np

from cluster import Config, read_truth, score, separate, tune_model_threshold
from data import Answers, build_answers, load_answers


# ----------------------------------------------------------------- tirages
def make_splits(ans: Answers, per_cat: int | None, repeats: int | None, trials: int, seed: int):
    """Renvoie (liste de (masque A, masque B), K utilisé, R utilisé)."""
    rng = np.random.default_rng(seed)
    prompt_cat = dict(zip(ans.pid.tolist(), ans.cat.tolist()))
    by_cat: dict[int, list[int]] = {}
    for p, c in prompt_cat.items():
        by_cat.setdefault(c, []).append(p)

    groups: dict[tuple[int, int], np.ndarray] = {}
    for i, key in enumerate(zip(ans.ep.tolist(), ans.pid.tolist())):
        groups.setdefault(key, []).append(i)
    groups = {k: np.array(v) for k, v in groups.items()}

    max_k = min(len(v) // 2 for v in by_cat.values())
    if max_k < 1:
        sys.exit("Il faut au moins 2 prompts par catégorie (un pour régler, un pour tester).")
    K = max_k if per_cat is None else min(per_cat, max_k)
    if per_cat is not None and per_cat > max_k:
        print(f"attention : --per-cat {per_cat} impossible (catégorie la plus petite : "
              f"{max_k * 2} prompts), K ramené à {K}", file=sys.stderr)
    min_rep = min(len(v) for v in groups.values())
    R = min_rep if repeats is None else min(repeats, min_rep)
    if R < 2:
        sys.exit(f"Il faut au moins 2 réponses par (endpoint, prompt) ; minimum trouvé : {min_rep}.")
    if repeats is not None and repeats > min_rep:
        print(f"attention : --repeats {repeats} impossible (minimum disponible {min_rep}), R ramené à {R}",
              file=sys.stderr)

    splits = []
    for _ in range(trials):
        sets = ([], [])
        for plist in by_cat.values():
            perm = rng.permutation(plist)
            sets[0].extend(perm[:K].tolist())
            sets[1].extend(perm[K:2 * K].tolist())
        masks = []
        for chosen in sets:
            chosen = set(chosen)
            m = np.zeros(len(ans), dtype=bool)
            for (e, p), idx in groups.items():
                if p in chosen:
                    m[rng.permutation(idx)[:R]] = True
            masks.append(m)
        splits.append(tuple(masks))
    return splits, K, R


# ----------------------------------------------------------------- un essai
def plateau(table):
    """(t_min, t_max) du plus long plateau de meilleur MCC dans le tableau (seuil, mcc)."""
    best = max(m for _, m in table)
    runs, cur = [], []
    for t, m in table:
        if m == best:
            cur.append(t)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    run = max(runs, key=len)
    return run[0], run[-1], best


def one_trial(ans: Answers, truth: dict, cfg: Config, mask_a: np.ndarray, mask_b: np.ndarray):
    A, B = ans.subset(mask_a), ans.subset(mask_b)
    tau_a, table_a, _ = tune_model_threshold(A, truth, cfg)
    lo, hi, best_a = plateau(table_a)
    rows, _ = separate(B, replace(cfg, model_threshold=tau_a))
    honest = score(truth, rows)
    tau_b, _, _ = tune_model_threshold(B, truth, cfg)
    rows_b, _ = separate(B, replace(cfg, model_threshold=tau_b))
    optimistic = score(truth, rows_b)
    return dict(tau=tau_a, honest=honest["model"], optimistic=optimistic["model"], tune_mcc=best_a,
                plateau=(lo, hi), wrong=[(a, b) for a, b, *_ in honest["wrong"]], tau_b=tau_b)


# ----------------------------------------------------------------- résumé
def summarize_runs(res):
    h = np.array([r["honest"] for r in res])
    o = np.array([r["optimistic"] for r in res])
    tau = np.array([r["tau"] for r in res])
    pw = np.array([min(r["plateau"][1], 1e6) - max(r["plateau"][0], -1e6) for r in res if r["tune_mcc"] > 0] or [np.nan])
    return dict(honest_mean=h.mean(), honest_std=h.std(), honest_min=h.min(),
                honest_p10=float(np.percentile(h, 10)), honest_one=float((h >= 0.999).mean()),
                optimistic_mean=o.mean(), tau_mean=tau.mean(), tau_std=tau.std(), plateau_mean=float(np.nanmean(pw)) if np.isfinite(pw).any() else float('nan'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, help="réponses des ref-* (.jsonl)")
    ap.add_argument("--truth", required=True, help="practice_answers.csv")
    ap.add_argument("--per-cat", type=int, default=None, help="prompts par catégorie dans chaque jeu (défaut : moitié)")
    ap.add_argument("--repeats", type=int, default=None, help="réponses par (endpoint, prompt) (défaut : le minimum disponible)")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--kernels", default="hamming", help="liste séparée par des virgules")
    ap.add_argument("--summaries", default="mean", help="liste séparée par des virgules")
    ap.add_argument("--method", default="average")
    ap.add_argument("--tokenizer", default="char")
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--noise-B", type=int, default=10, help="répétitions du plancher de bruit (10 pour aller vite)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    truth = read_truth(a.truth)
    ans = build_answers(load_answers(a.answers, "ref-"), a.tokenizer, L=a.L)
    if not all(e in truth for e in ans.endpoints):
        print("attention : certains endpoints n'ont pas de vérité dans --truth, ils seront ignorés au score",
              file=sys.stderr)

    splits, K, R = make_splits(ans, a.per_cat, a.repeats, a.trials, a.seed)
    n_cat = len(ans.categories)
    print(f"{len(ans)} réponses, {len(ans.endpoints)} endpoints, catégories {ans.categories}")
    print(f"plan par jeu : {n_cat} catégories x {K} prompts x {R} réponses = {n_cat * K * R} réponses par endpoint ; "
          f"{a.trials} essais ; jeux A (réglage) et B (test) sans prompt commun\n")

    results = {}
    for kernel, summary in itertools.product(a.kernels.split(","), a.summaries.split(",")):
        cfg = Config(kernel=kernel, summary=summary, method=a.method, noise_B=a.noise_B,
                     one_family=True, seed=a.seed)
        res = []
        for i, (ma, mb) in enumerate(splits):
            res.append(one_trial(ans, truth, cfg, ma, mb))
            print(f"\r  {kernel}/{summary} : essai {i + 1}/{len(splits)}", end="", file=sys.stderr)
        print(file=sys.stderr)
        results[(kernel, summary)] = res

    for (kernel, summary), res in results.items():
        s = summarize_runs(res)
        print(f"{kernel:<8} {summary:<7} MCC test {s['honest_mean']:.3f} ± {s['honest_std']:.3f}   "
              f"min {s['honest_min']:.2f}   P10 {s['honest_p10']:.2f}   MCC=1 : {100 * s['honest_one']:3.0f}%   "
              f"optimiste {s['optimistic_mean']:.3f}   tau {s['tau_mean']:.2f} ± {s['tau_std']:.2f}   "
              f"plateau {s['plateau_mean']:.2f}")

    best_key = max(results, key=lambda k: np.mean([r["honest"] for r in results[k]]))
    wrong = Counter(p for r in results[best_key] for p in r["wrong"])
    print(f"\nMeilleure configuration (MCC test moyen) : noyau={best_key[0]}, résumé={best_key[1]}")
    if wrong:
        print("Paires le plus souvent mal classées sur le jeu de test (essais où la paire est fausse) :")
        for (x, y), c in wrong.most_common(8):
            print(f"  {x} / {y} ({truth[x][2] or truth[x][1]} / {truth[y][2] or truth[y][1]}) : {c}/{a.trials}")
    else:
        print("Aucune paire mal classée sur le jeu de test.")
    print("\nLecture : MCC test = score honnête (tau réglé sur d'autres prompts) ; 'optimiste' = tau réglé sur le jeu "
          "de test lui-même (ce que fait run.py ref). Un grand écart entre les deux, ou un tau très variable, signale un "
          "réglage fragile. 'plateau' = largeur moyenne (en unités de z) des seuils qui donnent le meilleur MCC sur A, calculée seulement sur les essais où ce meilleur MCC est > 0 (nan sinon).")


if __name__ == "__main__":
    main()
