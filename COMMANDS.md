# Commandes terminal

Toutes les commandes se lancent **depuis la racine du dépôt**. Avec `uv`, rien à
installer : `uv run` crée `.venv` tout seul. Sans `uv`, remplace `uv run python`
par `python` dans un venv Python 3.12. Le fonctionnement est expliqué dans
[README_AGENTS.md](README_AGENTS.md).

## Installation

```bash
# uv (recommandé) : rien d'autre à faire
uv run python tools/gui.py --open

# venv + pip
python3.12 -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\Activate.ps1
pip install ortools pandas numpy                         # optionnel : tools/reference_*.py

# conda
conda create -n synthpop python=3.12 -y && conda activate synthpop

# Ollama (macOS / Linux) et modèles
curl -fsSL https://ollama.com/install.sh | sh
ollama serve                                  # si l'application n'est pas lancée
ollama pull phi3:mini                         # défaut : le plus fidèle (99,4 %)
ollama pull llama3.2:1b                       # plus rapide, moins fidèle
ollama pull llama3.2:3b                       # meilleure qualité
ollama pull huihui_ai/qwen3-abliterated:4b    # sans filtres
ollama list
```

## Construire les agents

```bash
# agents/ (500 agents à marges exactes, seed 0)
uv run python tools/build_agents.py constraint_cells.csv population.csv
uv run python tools/build_agents.py constraint_cells.csv population.csv --check     # vérifie sans écrire
uv run python tools/build_agents.py constraint_cells.csv population.csv --no-labels # A0=v1 bruts
uv run python tools/build_agents.py constraint_cells.csv population.csv --labels mon_fichier.json --seed 7 --out agents

# agents_ocean/ et agents_mix/ (personnalités Big Five)
uv run python tools/build_ocean.py --download   # télécharge BIG5 dans data/ocean/ puis construit
uv run python tools/build_ocean.py              # reconstruit depuis data/ocean/BIG5.csv
uv run python tools/build_ocean.py --seed 1 --n 300
```

## GUI

```bash
uv run python tools/gui.py                    # http://127.0.0.1:8765
uv run python tools/gui.py --open             # ouvre le navigateur
uv run python tools/gui.py --dataset ocean    # personnalités Big Five
uv run python tools/gui.py --dataset mix      # attributs + personnalité OCEAN
uv run python tools/gui.py --port 0           # port libre choisi par l'OS
uv run python tools/gui.py --port 9000 --agents agents/agents.jsonl
uv run python tools/gui.py --surveys surveys
uv run python tools/gui.py --social-state social/runs/gui-demo/state.json
```

## Discuter avec un agent

```bash
uv run python tools/chat_agent.py --list
uv run python tools/chat_agent.py --agent 42 --message "Tu fais quoi dans la vie ?"   # un tour
uv run python tools/chat_agent.py --agent 42                                          # REPL
uv run python tools/chat_agent.py --agent 42 --provider ollama --model phi3:mini
uv run python tools/chat_agent.py --agent random --seed 3 --no-stream
uv run python tools/chat_agent.py --agents agents_ocean/agents.jsonl --agent 7 --provider ollama
OPENAI_API_KEY=sk-... uv run python tools/chat_agent.py --agent 42 --provider openai
```

REPL : `/who`, `/attrs`, `/agent <id|clé|nom>`, `/reset`, `/quit`.

Variables : `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OLLAMA_HOST`,
`OLLAMA_MODEL`, `OLLAMA_THINK` (0 coupe la réflexion), `OLLAMA_NUM_CTX` (défaut 4096).

## Sonder la population

```bash
uv run python tools/survey.py surveys/demo.fr.json --provider mock --limit 8 --seed 0     # hors ligne
uv run python tools/survey.py surveys/demo.fr.json --one-per-cluster \
    --provider ollama --model phi3:mini --concurrency 2                                   # 302 profils
uv run python tools/survey.py surveys/demo.fr.json --where A1=v2 --crosstab A1,A9         # sous-population
uv run python tools/survey.py surveys/societe.fr.json --ids 1,5,23 --shuffle
uv run python tools/survey.py surveys/quotidien.fr.json --force                           # repart de zéro
uv run python tools/survey.py surveys/numerique.fr.json --agents agents_mix/agents.jsonl --limit 50
```

## Simulation sociale

```bash
uv run python tools/social_sim.py --list-topics
uv run python tools/social_sim.py --provider mock --limit 8 --max-ticks 5
uv run python tools/social_sim.py --provider ollama --model llama3.2:3b \
    --spark-rate 0.3 --tick-seconds 2 --max-ticks 50 --conversations-per-tick 4 --parallel 4
uv run python tools/social_sim.py --agents agents_ocean/agents.jsonl --out social/runs-agents_ocean

# conversation entre deux agents (id, clé, « Prénom Nom » ou random)
uv run python tools/social_sim.py --talk 12 47 --random-topic --turns 4
uv run python tools/social_sim.py --talk 12 47 --topic teletravail --refusal-rate 0.3
uv run python tools/social_sim.py --talk "Élise Garnier" "Louis Durand" --topic "faut-il interdire les trottinettes ?"
uv run python tools/social_sim.py --talk 12 47 --random-topic --provider ollama --model llama3.2:3b
uv run python tools/social_sim.py --talk 12 47 --topic teletravail --provider ollama --model llama3.2:3b \
    --agent-model 12=qwen2.5:3b --agent-model 47=llama3.2:1b

# groupes, mémoire, opinions
uv run python tools/social_sim.py --max-groups 20 --group-rate 0.4
uv run python tools/social_sim.py --group-min 3 --group-max 6 --group-radius 0.3
uv run python tools/social_sim.py --max-groups 0                      # sans groupes
uv run python tools/social_sim.py --memory-size 8 --opinion-influence 0.3
uv run python tools/social_sim.py --repeat-penalty 0.3                # évite les redites

# reprise et remise à zéro
uv run python tools/social_sim.py --run-id durable --max-ticks 20
uv run python tools/social_sim.py --resume social/runs/durable --max-ticks 20
uv run python tools/social_sim.py --run-id durable --reset --max-ticks 20

# inspecter un run
uv run python -c "import json;d=json.load(open('social/runs/durable/state.json'));print(d['tick'],d['stats'],len(d['affinity']),'paires',len(d['groups']),'groupes')"
wc -l social/runs/durable/events.jsonl
ls social/runs/durable/transcripts | wc -l
```

## Modèles : vitesse et fidélité

```bash
uv run python tools/bench_models.py --models qwen3:0.6b,llama3.2:1b,llama3.2:3b
uv run python tools/bench_models.py --models llama3.2:3b --pull            # télécharge si absent
uv run python tools/eval_fidelity.py --one-per-cluster \
    --models llama3.2:1b,qwen3:0.6b,huihui_ai/llama3.2-abliterate:3b
```

## Tests et qualité

```bash
uv run python -m unittest discover -s tests -v
uv run python -m unittest tests.test_gui -v           # un seul fichier
uvx ruff check tools tests
uvx ruff check tools tests --fix
```

## Générateur Java (population)

```bash
javac -encoding UTF-8 -d out src/*.java
java -cp out GreedyMain constraint_cells.csv --runs 10                          # écrit population.csv
java -cp out GreedyMain constraint_cells.csv --runs 20 --quiet --dentropy full --dmu 0 --deg4 0.5
java -cp out CheckPopulation constraint_cells.csv population.csv
uv run --extra reference python tools/reference_cpsat.py constraint_cells.csv 900 population.csv cpsat_population.csv
uv run --extra reference python tools/reference_ipf.py constraint_cells.csv
```

Après une nouvelle `population.csv`, relance `build_agents.py` puis `build_ocean.py`
(le jeu `mix` dépend de `agents/`).
