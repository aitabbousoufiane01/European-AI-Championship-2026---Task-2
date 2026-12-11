"""Pose les prompts aux endpoints NOTÉS ep-01 ... ep-33. Chaque réponse est DÉCOMPTÉE du budget (100 par endpoint
pour toute la compétition) : ce script refuse de dépasser un plafond que vous fixez.

    PowerShell : $env:API_KEY="votre_cle"      bash : export API_KEY="votre_cle"
    python collect_ep.py                 -> affiche seulement le plan et le coût (rien n'est envoyé)
    python collect_ep.py --go            -> envoie vraiment les requêtes

Options :
    --prompts ep_prompts.jsonl   prompts (les MÊMES doivent être posés aux ref-* pour régler le seuil)
    --answers answers.jsonl      fichier de réponses (relançable : les réponses déjà présentes sont sautées)
    --repeats 4                  réponses par (endpoint, prompt) ; il en faut 4 pour le plancher de bruit
    --max-tokens 64              tokens max par réponse ; MÊME valeur que pour les ref-* (serveur : 256 max)
    --cap 50                     plafond total de réponses utilisées par endpoint, toutes collectes confondues

Garde-fous :
  - refuse si un prompt dépasse ~1000 tokens estimés (limite serveur : 1024) ou si max-tokens > 256 ;
  - calcule, pour chaque ep-*, réponses déjà utilisées + nouvelles réponses prévues, et refuse si cela dépasse --cap ;
  - sans --go, n'envoie rien.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import task_template as tt


def est_tokens(text: str) -> int:
    """Estimation prudente du nombre de tokens (le vrai tokenizer est inconnu) : max(mots x 2, caractères / 2)."""
    return max(len(text.split()) * 2, len(text) // 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="prompts/ep_prompts.jsonl")
    ap.add_argument("--answers", default="data/answers.jsonl")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--go", action="store_true", help="envoyer vraiment (sinon : plan seulement)")
    a = ap.parse_args()

    key = os.environ.get("API_KEY", "").strip()
    if not key:
        sys.exit("Définissez la variable d'environnement API_KEY (la vraie clé, pas le texte 'votre_cle').")
    tt.API_KEY = key

    if not 1 <= a.max_tokens <= 256:
        sys.exit("--max-tokens doit être entre 1 et 256 (limite du serveur).")
    prompts = tt.read_prompts(Path(a.prompts))
    too_long = [pid for pid, p in prompts if est_tokens(p) > 1000]
    if too_long:
        sys.exit(f"Prompts probablement trop longs (> ~1000 tokens) : {too_long}")
    if a.repeats < 4:
        print(f"attention : {a.repeats} répétitions < 4 : le plancher de bruit ne sera pas calculable (mode dégradé).")

    session = tt.make_session()
    left = tt.get_budget(session)
    eps = sorted(e for e in left if e.startswith("ep-"))
    done = set()
    out = Path(a.answers)
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {(r["endpoint"], str(r["id"]), r["repeat"]) for r in (json.loads(l) for l in f if l.strip())}

    plan, problems = {}, []
    for e in eps:
        new = sum((e, pid, rep) not in done for pid, _ in prompts for rep in range(a.repeats))
        used = 100 - left[e]
        plan[e] = (used, new)
        if used + new > a.cap:
            problems.append(f"{e} : déjà {used} utilisées + {new} prévues = {used + new} > plafond {a.cap}")

    total_new = sum(n for _, n in plan.values())
    print(f"{len(prompts)} prompts x {a.repeats} répétitions = {len(prompts) * a.repeats} réponses par endpoint, "
          f"{a.max_tokens} tokens max chacune ; {len(eps)} endpoints ep-* ; {total_new} requêtes à envoyer")
    used_vals = sorted({u for u, _ in plan.values()})
    print(f"réponses déjà utilisées par endpoint : {used_vals} (sur 100) ; plafond fixé : {a.cap}")
    print(f"durée indicative : {total_new / 25:.0f} à {total_new / 10:.0f} minutes (selon la charge du serveur)")
    if problems:
        print("\nREFUSÉ, le plafond serait dépassé :")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)
    if not a.go:
        print("\nPlan seulement : rien n'a été envoyé. Ajoutez --go pour lancer la collecte.")
        return
    tt.query(prompts, output=out, endpoints=eps, repeats=a.repeats, max_tokens=a.max_tokens)


if __name__ == "__main__":
    main()
