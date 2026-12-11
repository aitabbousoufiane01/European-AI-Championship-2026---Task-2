"""Pose les prompts aux endpoints ref-* (aucun ep-* n'est touché).

    PowerShell : $env:API_KEY="votre_cle"
    python collect_ref.py                                   (prompts par défaut : prompts/ep_prompts.jsonl)
    python collect_ref.py prompts/prompts_pool.jsonl data/pool_answers.jsonl 4
                          ^ fichier de prompts   ^ fichier de réponses   ^ répétitions

Relançable : les réponses déjà présentes dans data/pool_answers.jsonl sont sautées.
Arrêt possible à tout moment (Ctrl+C) : les réponses reçues sont déjà enregistrées.
Puis : python src/run.py ref --answers data/pool_answers.jsonl --truth data/practice_answers.csv
"""
import os
import sys
from pathlib import Path

import query_reference as q

PROMPTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prompts/ep_prompts.jsonl")
ANSWERS = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/pool_answers.jsonl")
REPEATS = int(sys.argv[3]) if len(sys.argv) > 3 else 6   # réponses par (endpoint, prompt)

key = os.environ.get("API_KEY", "").strip()      # "API_KEY" est le NOM de la variable, pas la clé
if not key:
    sys.exit("Définissez la variable d'environnement API_KEY : $env:API_KEY=\"votre_cle\"")
q.API_KEY = key

budget = q.get_budget(q.make_session())
refs = [e for e in budget if e.startswith("ref-")]          # uniquement les ref-*
print("Endpoints interrogés :", ", ".join(refs))
q.query(q.read_prompts(PROMPTS), output=ANSWERS,
        endpoints=refs, repeats=REPEATS)
