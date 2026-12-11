"""Vérifie deux signaux qui pourraient être bien plus puissants que le MMD.

1) DÉTERMINISME (gratuit, aucune requête) : lit les fichiers de réponses déjà collectés et dit, pour chaque endpoint,
   pour combien de prompts les répétitions sont toutes identiques. Puis compare les endpoints entre eux : pour chaque
   paire, la part des prompts où ils ont donné EXACTEMENT les mêmes textes. Si le décodage est déterministe, deux
   endpoints aux mêmes poids (et sans déguisement de prompt) donnent des textes identiques.

2) MÉTADONNÉES DE L'API (option --api, uniquement sur les ref-*, gratuit) : affiche la réponse brute (en-têtes,
   champ usage, etc.) et mesure le temps de réponse et la vitesse (tokens/seconde) de chaque ref-*.

    python check_signals.py                                  # analyse 1 sur pool_answers.jsonl et answers.jsonl
    python check_signals.py --files pool_answers.jsonl       # un seul fichier
    python check_signals.py --api                            # analyse 1 + 2 (définir API_KEY avant)
"""
import argparse
import collections
import csv
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path


# ----------------------------------------------------------------- 1) déterminisme
def load(path):
    g = collections.defaultdict(list)                   # (endpoint, id) -> [réponses]
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                g[(r["endpoint"], str(r["id"]))].append(r.get("response") or "")
    return g


def read_truth(path="data/practice_answers.csv"):
    out = {}
    if Path(path).exists():
        for r in csv.reader(open(path, encoding="utf-8-sig")):
            if len(r) >= 3 and r[0].startswith("ref-"):
                out[r[0]] = (r[2].strip(), r[3].strip() if len(r) > 3 else "")
    return out


def determinism(path, truth):
    g = load(path)
    eps = sorted({e for e, _ in g})
    pids = sorted({p for _, p in g})
    print(f"\n=== {path} : {len(eps)} endpoints, {len(pids)} prompts ===")

    print("\n[a] Prompts dont TOUTES les répétitions sont identiques (déterministe = n/n) :")
    det = {}
    for e in eps:
        groups = [g[(e, p)] for p in pids if len(g.get((e, p), [])) >= 2]
        same = sum(len(set(v)) == 1 for v in groups)
        det[e] = (same, len(groups))
        extra = f"  ({truth[e][1][:25]})" if e in truth else ""
        print(f"  {e}: {same}/{len(groups)}{extra}")
    tot_same = sum(s for s, _ in det.values()); tot = sum(n for _, n in det.values())
    print(f"  -> au total {tot_same}/{tot} ({100 * tot_same / max(tot, 1):.0f} %) des (endpoint, prompt) sont déterministes")

    print("\n[b] Paires d'endpoints qui donnent EXACTEMENT les mêmes textes (part des prompts, ensemble des réponses) :")
    pairs = []
    for a, b in itertools.combinations(eps, 2):
        common = [p for p in pids if (a, p) in g and (b, p) in g]
        if not common:
            continue
        same = sum(set(g[(a, p)]) == set(g[(b, p)]) for p in common)
        share = sum(bool(set(g[(a, p)]) & set(g[(b, p)])) for p in common)   # au moins un texte en commun
        pairs.append((same / len(common), share / len(common), a, b))
    pairs.sort(reverse=True)
    shown = [x for x in pairs if x[1] > 0][:40]
    if not shown:
        print("  aucune paire ne partage le moindre texte identique : pas de décodage déterministe exploitable.")
    for s, sh, a, b in shown:
        tag = ""
        if a in truth and b in truth:
            tag = "  [vérité : " + ("MÊME modèle" if truth[a][0] == truth[b][0] else "modèles différents") + "]"
        print(f"  {a} / {b} : textes identiques {100 * s:3.0f} %, au moins un texte commun {100 * sh:3.0f} %{tag}")

    # groupes par « au moins un texte commun sur la majorité des prompts » (aperçu d'une méthode par textes exacts)
    parent = {e: e for e in eps}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for s, sh, a, b in pairs:
        if sh >= 0.5:
            parent[find(a)] = find(b)
    grp = collections.defaultdict(list)
    for e in eps:
        grp[find(e)].append(e)
    multi = [v for v in grp.values() if len(v) > 1]
    print(f"\n[c] Groupes d'endpoints partageant un texte identique sur au moins 50 % des prompts : {len(multi)} groupe(s)")
    for v in sorted(multi, key=len, reverse=True):
        print("  " + ", ".join(v) + ("   <- " + ", ".join(truth[e][1][:12] for e in v) if all(e in truth for e in v) else ""))


# ----------------------------------------------------------------- 2) métadonnées de l'API
def api_probe():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import query_reference as q
    key = os.environ.get("API_KEY", "").strip()
    if not key:
        sys.exit("Définissez API_KEY (la vraie clé).")
    q.API_KEY = key
    s = q.make_session()
    refs = sorted(e for e in q.get_budget(s) if e.startswith("ref-"))
    prompts = ["Count from 1 to 40, separated by commas.",
               "Write two sentences about the ocean.",
               "Répondez en un mot : quelle est la capitale de la France ? Привет, 你好, مرحبا."]
    print("\n=== Métadonnées de l'API (ref-* uniquement) ===")

    def post(ep, prompt, max_tokens=64):
        for attempt in range(30):
            t0 = time.time()
            r = s.post(f"{q.BASE_URL}/chat/completions", timeout=180,
                       json={"model": ep, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]})
            dt = time.time() - t0
            if r.status_code != 429:
                return r, dt
            if attempt == 0:
                print(f"  ({ep} : 429, on attend une place libre : {r.text[:120]})")
            time.sleep(int(r.headers.get("Retry-After", 5)))
        return r, dt

    r, dt = post(refs[0], prompts[0])
    print(f"Réponse complète de {refs[0]} (HTTP {r.status_code}, {dt:.2f} s)")
    print("en-têtes :", json.dumps(dict(r.headers), indent=1, ensure_ascii=False))
    try:
        print("corps :", json.dumps(r.json(), indent=1, ensure_ascii=False)[:2500])
    except ValueError:
        print("corps (texte) :", r.text[:500])

    print(f"\n{'endpoint':<8} {'prompt':<7} {'s':>6} {'tok_prompt':>10} {'tok_rép':>8} {'tok/s':>7}  autres champs")
    speed = collections.defaultdict(list)
    for ep in refs:
        for i, p in enumerate(prompts):
            r, dt = post(ep, p)
            try:
                body = r.json()
            except ValueError:
                body = {}
            u = body.get("usage") or {}
            ct = u.get("completion_tokens")
            text = ""
            try:
                text = body["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                pass
            tps = (ct or len(text.split())) / dt if dt > 0 else float("nan")
            speed[ep].append(tps)
            others = {k: body.get(k) for k in ("model", "system_fingerprint") if body.get(k) is not None}
            print(f"{ep:<8} {i:<7} {dt:6.2f} {str(u.get('prompt_tokens')):>10} {str(ct):>8} {tps:7.1f}  {others}")
    print("\nVitesse médiane (tokens ou mots par seconde) par endpoint :")
    truth = read_truth()
    for ep in refs:
        print(f"  {ep}: {statistics.median(speed[ep]):6.1f}   {truth.get(ep, ('', ''))[1][:30]}")
    print("\nÀ lire : tok_prompt différent pour un même prompt = tokenizer différent ou texte ajouté (prompt système) ;"
          " vitesse nettement différente = matériel, quantification ou adaptateur différents (mesure bruitée).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="*", default=["data/pool_answers.jsonl", "data/answers.jsonl"])
    ap.add_argument("--api", action="store_true", help="interroger aussi l'API (ref-* seulement)")
    a = ap.parse_args()
    truth = read_truth()
    for f in a.files:
        if Path(f).exists():
            determinism(f, truth)
        else:
            print(f"(fichier absent : {f})")
    if a.api:
        api_probe()


if __name__ == "__main__":
    main()
