# Agents : identités, personnalités, GUI et simulation sociale

Couche **agents** au-dessus de la population synthétique (branche
`feature/agents-update`). Le générateur Java produit 500 individus qui
respectent exactement 45 tables de marges ; cette couche en fait des agents avec
qui l'on discute, que l'on sonde et que l'on fait vivre ensemble.

**Toutes les commandes sont dans [COMMANDS.md](COMMANDS.md).** Démarrage :

```bash
uv run python tools/gui.py --open                  # http://127.0.0.1:8765
uv run python -m unittest discover -s tests -v     # 136 tests
```

Python 3.12, **bibliothèque standard uniquement** pour la GUI, la CLI, la sonde
et la simulation. Fournisseurs : `mock` (hors ligne, valide le pipeline),
`ollama` (local, `phi3:mini` par défaut, le plus fidèle mesuré), `openai`.

```
constraint_cells.csv + population.csv ─► build_agents.py ─► agents/ ─┬─► build_ocean.py ─► agents_mix/
                    BIG5 (Open Psychometrics) ─► build_ocean.py ─► agents_ocean/        │
                                                                                       ▼
                     gui.py · chat_agent.py · survey.py · social_sim.py · eval_fidelity.py
```

---

## 1. Jeux d'agents

| Jeu (`--dataset`) | Dossier | Contenu |
|---|---|---|
| `base` (défaut) | `agents/` | 500 agents, 12 attributs `A0..A11` à marges exactes |
| `ocean` | `agents_ocean/` | 500 répondants réels du questionnaire Big Five : sexe, classe d'âge, 5 traits |
| `mix` | `agents_mix/` | les agents de `base` (marges inchangées) + la personnalité d'un répondant de **même sexe et même classe d'âge** |

**Identités uniques.** `population.csv` n'a que **302 profils distincts** pour
500 lignes. `build_agents.py` ajoute `prenom` et `nom` (hors tables, aucune
marge ne change, prénom cohérent avec le sexe), d'où 500 `identity_key`
(SHA-256 tronqué) et `stable_id` (UUIDv5) distincts. Les **copies exactes** ne
sont pas masquées : `cluster_id`, `copy_index` et `copies` les exposent
(198 lignes redondantes, jusqu'à ×48). Elles répondent de façon quasi identique :
pour sonder, préférer « un par profil ».

**OCEAN.** Source : jeu « BIG5 » d'Open Psychometrics (50 items IPIP, 15 643
adultes complets retenus sur ~19 700). Score d'un trait = moyenne des 10 items
après inversion des items négatifs ; niveaux faible / moyen / élevé = terciles.
Le prompt décrit la personnalité et demande d'en tenir compte sans citer les
scores. Le grand jeu IPIP-FFM n'a ni âge ni sexe, d'où BIG5 pour l'appariement.
Données brutes dans `data/` (non versionnées).

**Libellés.** Les vrais libellés de `A0..A11` ne sont pas dans le repo :
`tools/agent_labels.fr.json` en propose une interprétation plausible, à
corriger si la vraie sémantique est connue.

| Code | Attribut | Valeurs (effectifs) |
|---|---|---|
| A0 | diplôme | bac ou plus 461 · sans diplôme 28 · CAP/BEP 11 |
| A1 | sexe | femme 254 · homme 244 · autre 2 |
| A2 | résidence | grande ville 398 · rural 94 · outre-mer 8 |
| A3 | logement | propriétaire 347 · locataire 142 · logé gratuitement 11 |
| A4 | situation familiale | en couple 313 · célibataire 99 · divorcé/veuf 88 |
| A5 | revenu du ménage | 1 500–2 500 € 278 · < 1 500 € 177 · > 2 500 € 45 |
| A6 | nationalité | française 454 · autre UE 27 · hors UE 19 |
| A7 | enfants à charge | oui 352 · non 134 · non renseigné 14 |
| A8 | Internet | oui 490 · non 10 |
| A9 | classe d'âge | 18–39 251 · 40–59 141 · 60+ 108 |
| A10 | voiture | une 448 · aucune 48 · deux ou plus 4 |
| A11 | santé perçue | bon 261 · très bon 169 · limité 70 |

**Format `agents.jsonl`** : une ligne par agent avec `id`, `stable_id`,
`identity_key`, `cluster_id`, `copy_index`, `copies`, `prenom`, `nom`,
`attributes`, `persona` (prompt système) et, pour `ocean`/`mix`, `ocean`
(scores, âge, sexe, pays, ligne source). L'identité n'est pas dans le prompt.

---

## 2. GUI

Écoute sur `127.0.0.1`, **sans authentification** : ne pas l'exposer sur un
réseau. Si le port est occupé, elle essaie les 10 suivants.

| Zone | Contenu |
|---|---|
| **Agents** | liste, recherche nom/clé/id, filtre `attribut = valeur`, badge `×N` des copies |
| **Atlas** | essaim de billes à yeux qui sautent de temps en temps ; un filtre les regroupe en cellules X × Y ; clic = sélection ; survol = affinité |
| **Attributs / Copies exactes** | distributions des marges ; profils partagés, membres cliquables |
| **Sonder** | questionnaire ou question personnalisée sur tout / un par profil / filtre / échantillon |
| **Chat** | conversation avec l'agent, en flux ; « Faire discuter avec » un autre agent |
| **Simulation** | lance, met en pause, reprend, charge, exporte un run social |

**Panneau chat.** Les attributs tiennent sur une ligne à défilement horizontal
(molette comprise). Copies, affinités, groupe et opinions sont repliés dans la
tuile « Profil, affinités, opinions ». Changer d'agent repart d'un historique vide.

**Faire discuter deux agents.** Sous l'en-tête du chat : partenaire (nom, `#id`
ou « au hasard »), sujet facultatif, risque de refus de base (10 %).
- Le **refus** reste possible et augmente quand l'affinité est basse.
- Les répliques s'affichent **en direct**, avec une bulle dans l'Atlas.
- **20 répliques au plus**, arrêt anticipé sur **consensus** quand les
  dernières répliques des deux agents vont dans le même sens : positif (« tu as
  raison », « exactement ») ou négatif (« pas d'accord », « chacun son avis ») ;
  « c'est vrai » ne compte que sans « mais » ; pas d'arrêt avant 6 répliques.
- **Ouverture percutante** : prise de position, question directe ou fait
  concret ; « Bonjour », « J'ai apprécié », « Je suis étonné » sont proscrits
  (règle partagée avec la simulation).
- La raison de fin et l'évolution d'affinité s'affichent ; journal dans
  `social/talks*/`.

**Bulles de l'Atlas.** Première réplique de chaque participant au-dessus de sa
bille ; un refus affiche « On discute ? » puis « Non merci : raison » en rouge.

**Symboles de l'Atlas.** Bille grise = profil unique, orange = profil dupliqué ;
anneau coloré = membre d'un groupe (une couleur par groupe) ; anneau teal =
agent sélectionné ; trait pointillé = affinité (rouge faible, vert forte).

**Simulation depuis la GUI.** Lance `social_sim.py` en sous-processus sur toute
la population (champ `Agents` vide). Réglages : ticks, vitesse, conversations
par tick (4), génération parallèle (4). Taux figés : spark 0,5, groupes 0,35,
refus 0,1. L'état est relu chaque seconde : affinités, groupes, opinions,
positions animées, petits sauts des agents qui viennent de parler. Chaque jeu a
ses runs : `social/runs/`, `social/runs-agents_ocean/`, `social/runs-agents_mix/`.

---

## 3. Conversation (CLI)

`chat_agent.py` : un tour (`--message`) ou REPL, agent désigné par id, clé ou
nom. Flux jeton par jeton, nouvelle tentative sur erreurs réseau et codes
429/5xx, historique coupé par budget de tokens (`--budget-tokens`, 3000) pour ne
jamais tronquer la persona. `OLLAMA_NUM_CTX` trop petit tronque la persona sans
erreur visible. Le prompt exige de répondre avec **exactement** la valeur du
profil, mais un petit modèle n'est pas toujours fidèle : vérifier sur un
échantillon.

---

## 4. Sonde

`survey.py` (ou l'onglet **Sonder**) pose le même questionnaire à une sélection
d'agents et agrège. Questionnaire JSON : une question avec `choices` est fermée
(réponse rapprochée du choix, accents et casse ignorés), sans `choices` elle est
libre. Questionnaires fournis : `demo`, `societe`, `numerique`, `quotidien`. Dans
la GUI, « Question personnalisée » : ouverte si aucune option, à choix sinon
(une par ligne).

Sélection : tous, `--one-per-cluster` (302), `--where A1=v2`, `--ids`,
`--limit N --seed S`. Concurrence bornée (1–4 pour Ollama). Les réponses sont
écrites au fil de l'eau (`surveys/*.answers.jsonl`) et une relance reprend où
elle s'est arrêtée (`--force` repart de zéro). Rapport : répartition,
proportions, erreurs, tableaux croisés (`--crosstab`).

---

## 5. Simulation sociale (`social_sim.py`)

Les agents vivent dans un plan 2D. À chaque tick, ils bougent un peu ; avec la
probabilité `--spark-rate`, deux agents proches discutent d'un sujet de
`tools/topics.fr.json` (145 sujets, 19 catégories), 4 à 8 répliques, chacun
dans sa propre session.

| Mécanisme | Règle |
|---|---|
| **Partenaire** | poids `exp(-distance / 0.15) × (0.25 + 1.5 × affinité)` |
| **Refus** | probabilité `refusal_rate + (0.5 − affinité) × 0.4`, avant tout appel au modèle, même en paire imposée ; coûte −0,02 d'affinité |
| **Affinité** | symétrique 0..1, départ 0,5 ; ±0,08 selon la conversation, modulée par l'accord d'opinion |
| **Groupes** | 3 à 5 membres proches et liés ; adhésion, départ, dissolution ; cohésion = 0,6 × affinité + 0,4 × proximité ; conversation collective avec la probabilité `--group-rate` |
| **Mémoire** | par paire : 5 derniers sujets, humeur, refus ; un sujet déjà traité est pénalisé (`--repeat-penalty`) et rappelé dans le prompt |
| **Opinions** | par agent et sujet, 0..1 ; rapprochement vers la moyenne du groupe (`--opinion-influence`) |
| **Débit** | `--conversations-per-tick` et `--parallel` ; effets appliqués séquentiellement, donc résultat identique à seed égale |

Sorties dans `social/runs/<run-id>/` : `config.json`, `events.jsonl`
(conversations et refus), `transcripts/`, `state.json` (positions, affinités,
groupes, mémoire, opinions). `--resume` reprend un run, `--reset` l'efface,
`--talk A B` fait une conversation unique.

---

## 6. Quel modèle ?

Un seul modèle sert les 500 agents (la persona est dans le prompt). Mesures
refaites sur Apple M2, 8 Go : chaque modèle est téléchargé seul, chronométré
(`bench_models.py`, médiane de 2 réponses), puis évalué par `eval_fidelity.py`
sur **30 profils distincts × 12 attributs = 360 questions** (température 0,
seed 0 ; résultats bruts dans `docs/model_fidelity.json`). Au-delà de 20 s par réponse, la fidélité n'est pas mesurée. Seul le
modèle le plus fidèle reste installé (actuellement : `phi3:mini`).

Mesure terminée : 11 modèles évalués.

| Modèle | Taille | Latence | tok/s | Fidélité |
|---|---|---|---|---|
| `qwen2.5:0.5b` | 0.4G | 0,8 s | 129 | 84,4 % |
| `qwen3:0.6b` | 0.5G | 0,6 s | 124 | 96,7 % |
| `gemma3:1b` | 0.8G | 1,3 s | 69 | 80,6 % |
| `llama3.2:1b` | 1.3G | 1,4 s | 64 | 91,7 % |
| `qwen2.5:1.5b` | 1.0G | 1,6 s | 68 | 93,1 % |
| `llama3.2:3b` | 2.0G | 2,3 s | 40 | 95,8 % |
| **`phi3:mini`** | 2.2G | 3,3 s | 37 | 99,4 % |
| `huihui_ai/llama3.2-abliterate:3b` | 2.2G | 2,9 s | 40 | 95,8 % |
| `huihui_ai/qwen3-abliterated:4b` | 2.5G | 3,1 s | 30 | 98,9 % |
| `dolphin3:8b` | 4.9G | 5,3 s | 13 | 98,1 % |
| `llama3.1:8b` | 4.9G | 9,1 s | 14 | 96,7 % |

La fidélité mesure le respect des attributs factuels, pas la qualité d'une
conversation entre agents : un modèle plus gros dialogue mieux même s'il n'est
pas plus fidèle. Un modèle sans filtres (« abliterated ») n'est pas sans biais.

---

## 7. Garanties et limites

**Garanti et testé** : erreur L1 = 0 sur les 45 tables (aussi pour `mix`),
identités sans collision, sortie déterministe octet à octet à seed égale,
`--check` en CI, provenance dans `manifest.json` (seed, commit, SHA-256 des
entrées).

**Pas garanti** :
- 500 profils démographiquement distincts : il n'y en a que 302 ;
- la fidélité d'un petit modèle : elle se mesure ;
- la vraie sémantique de `A0..A11` : les libellés sont une interprétation ;
- la représentativité : la population est synthétique ;
- l'absence de stéréotypes ou d'erreurs factuelles ;
- la détection de consensus, qui repose sur des marqueurs lexicaux et peut se
  tromper.

Voir aussi `README.md` (algorithme greedy, dé-clonage, optimum CP-SAT) et
`ROADMAP.md` (pistes d'amélioration).
