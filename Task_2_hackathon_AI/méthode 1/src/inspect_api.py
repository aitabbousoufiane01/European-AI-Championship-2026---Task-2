"""Affiche la réponse BRUTE de l'API pour quelques endpoints ref-* : tous les champs JSON, les en-têtes HTTP
et le temps de réponse. Sert à voir s'il existe d'autres signaux que le texte (usage, tokens, latence...).

    PowerShell : $env:API_KEY="votre_cle"      bash : export API_KEY="votre_cle"
    python inspect_api.py

Coût : 2 requêtes par endpoint ref-* (gratuites, aucun ep-* n'est touché).
"""
import json
import os
import sys
import time

import query_reference as q

PROMPT = "Answer with one word: what is the capital of France?"
LONG_PROMPT = "Répondez en un mot : quelle est la capitale de la France ? Привет, 你好, مرحبا."

key = os.environ.get("API_KEY", "").strip()
if not key:
    sys.exit("Définissez la variable d'environnement API_KEY.")
q.API_KEY = key
session = q.make_session()
refs = [e for e in q.get_budget(session) if e.startswith("ref-")]

summary = []
for ep in refs:
    for prompt in (PROMPT, LONG_PROMPT):
        t0 = time.time()
        r = session.post(f"{q.BASE_URL}/chat/completions", timeout=180,
                         json={"model": ep, "max_tokens": 16, "messages": [{"role": "user", "content": prompt}]})
        dt = time.time() - t0
        try:
            body = r.json()
        except ValueError:
            body = {"texte_brut": r.text[:300]}
        if ep == refs[0] and prompt == PROMPT:
            print("=== Réponse complète pour", ep, "===")
            print("statut HTTP :", r.status_code)
            print("en-têtes :", json.dumps(dict(r.headers), indent=1, ensure_ascii=False))
            print("corps :", json.dumps(body, indent=1, ensure_ascii=False))
        usage = body.get("usage", {}) if isinstance(body, dict) else {}
        content = ""
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            pass
        summary.append((ep, "court" if prompt == PROMPT else "multilingue", r.status_code, round(dt, 2),
                        usage.get("prompt_tokens"), usage.get("completion_tokens"),
                        body.get("model") if isinstance(body, dict) else None, content[:40].replace("\n", " ")))

print("\n=== Résumé ===")
print(f"{'endpoint':<8} {'prompt':<12} {'HTTP':<5} {'secondes':<9} {'tok_prompt':<11} {'tok_rép':<8} {'model':<12} début de la réponse")
for ep, kind, st, dt, pt, ct, model, content in summary:
    print(f"{ep:<8} {kind:<12} {st:<5} {dt:<9} {str(pt):<11} {str(ct):<8} {str(model):<12} {content}")
print("\nÀ regarder : tok_prompt différent d'un endpoint à l'autre pour le même prompt = tokenizers différents "
      "(familles différentes) ; temps très différents = matériel ou quantification différents (bruité : à répéter).")
