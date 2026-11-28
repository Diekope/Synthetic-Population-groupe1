"""Construit deux jeux d'agents de personnalité OCEAN (Big Five).

Source : le jeu de données public « BIG5 » d'Open Psychometrics (~19 700
répondants, 50 items IPIP, âge et sexe déclarés). Il est téléchargé dans
`data/ocean/` (non versionné) avec `--download`.

  https://openpsychometrics.org/_rawdata/BIG5.zip

Deux sorties, au même format que `agents/` (consommables par la GUI, la CLI,
la sonde et la simulation) :

  agents_ocean/ : 500 répondants réels tirés au hasard (18 ans et plus).
                  Attributs : sexe, classe d'âge, niveau sur chaque trait.
  agents_mix/   : les 500 agents de `agents/` (marges exactes inchangées),
                  chacun apparié à un répondant de même sexe et même classe
                  d'âge, tiré sans remise. Le profil OCEAN s'ajoute au profil.

Scores : moyenne des 10 items du trait (1..5) après inversion des items
négatifs. Niveaux faible / moyen / élevé : terciles calculés sur les
répondants adultes du jeu de données.

Exemples :
  uv run python tools/build_ocean.py --download
  uv run python tools/build_ocean.py
  uv run python tools/gui.py --dataset ocean --open
  uv run python tools/gui.py --dataset mix --open
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
import uuid
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_agents  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_URL = "https://openpsychometrics.org/_rawdata/BIG5.zip"
DEFAULT_DATA = ROOT / "data" / "ocean" / "BIG5.csv"

TRAITS = ["O", "C", "E", "A", "N"]
TRAIT_KEY = {t: f"OCEAN_{t}" for t in TRAITS}
TRAIT_LABEL = {
    "O": "ouverture à l'expérience",
    "C": "conscienciosité",
    "E": "extraversion",
    "A": "agréabilité",
    "N": "névrosisme (instabilité émotionnelle)",
}
# Items à score inversé (clé IPIP 50 items).
REVERSED = {
    "E": {2, 4, 6, 8, 10},
    "N": {2, 4},
    "A": {1, 3, 5, 7},
    "C": {2, 4, 6, 8},
    "O": {2, 4, 6},
}
LEVELS = ["faible", "moyen", "élevé"]
DESCRIPTIONS = {
    "O": {"faible": "tu préfères le concret, les habitudes et ce qui a fait ses preuves",
          "moyen": "tu es curieux(se) sans excès, ouvert(e) à la nouveauté quand elle a un intérêt",
          "élevé": "tu es très curieux(se), imaginatif(ve), tu aimes les idées abstraites et la nouveauté"},
    "C": {"faible": "tu es spontané(e), peu organisé(e), tu remets volontiers à plus tard",
          "moyen": "tu es assez organisé(e) mais sans rigidité",
          "élevé": "tu es très organisé(e), rigoureux(se), fiable et tu planifies"},
    "E": {"faible": "tu es réservé(e), discret(ète), tu parles peu et préfères le calme",
          "moyen": "tu es sociable avec mesure, à l'aise sans chercher l'attention",
          "élevé": "tu es très sociable, bavard(e), enthousiaste et tu aimes être entouré(e)"},
    "A": {"faible": "tu es direct(e), critique, peu enclin(e) aux compromis",
          "moyen": "tu es plutôt bienveillant(e) mais tu sais dire non",
          "élevé": "tu es chaleureux(se), conciliant(e), attentif(ve) aux autres"},
    "N": {"faible": "tu es calme, stable, rarement stressé(e)",
          "moyen": "tu ressens parfois du stress mais tu le gères",
          "élevé": "tu es facilement inquiet(ète), stressé(e) et tes humeurs varient"},
}
SEX = {"1": "homme", "2": "femme", "3": "autre ou non précisé"}
# Codes du jeu de base (tools/agent_labels.fr.json) pour le sexe et l'âge.
BASE_SEX = {"v0": "homme", "v1": "autre ou non précisé", "v2": "femme"}
BASE_AGE = {"v0": "18 à 39 ans", "v1": "40 à 59 ans", "v2": "60 ans et plus"}
SEX_TO_BASE = {v: k for k, v in BASE_SEX.items()}


def age_class(age: int) -> str:
    if age < 40:
        return "18 à 39 ans"
    if age < 60:
        return "40 à 59 ans"
    return "60 ans et plus"


def download(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "synthetic-population-agents"})
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = r.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if n.endswith("data.csv"))
        dest.write_bytes(z.read(name))
    print(f"Téléchargé : {dest} ({dest.stat().st_size // 1024} Ko)")


def load_respondents(path: Path) -> list[dict]:
    """Répondants adultes complets, avec scores 1..5 par trait."""
    out = []
    with path.open(encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            try:
                age = int(row["age"])
            except ValueError:
                continue
            if not 18 <= age <= 99 or row.get("gender") not in SEX:
                continue
            scores = {}
            for t in TRAITS:
                items = []
                for k in range(1, 11):
                    v = int(row.get(f"{t}{k}") or 0)
                    if not 1 <= v <= 5:
                        break
                    items.append(6 - v if k in REVERSED[t] else v)
                if len(items) != 10:
                    break
                scores[t] = round(sum(items) / 10, 2)
            if len(scores) != len(TRAITS):
                continue
            out.append({"row": i + 1, "age": age, "sex": SEX[row["gender"]],
                        "age_class": age_class(age), "country": row.get("country") or "",
                        "scores": scores})
    if not out:
        raise SystemExit(f"Aucun répondant exploitable dans {path}")
    return out


def tertiles(respondents: list[dict]) -> dict[str, tuple[float, float]]:
    cuts = {}
    for t in TRAITS:
        xs = sorted(r["scores"][t] for r in respondents)
        cuts[t] = (xs[len(xs) // 3], xs[2 * len(xs) // 3])
    return cuts


def level(score: float, cut: tuple[float, float]) -> str:
    return LEVELS[0] if score < cut[0] else (LEVELS[1] if score < cut[1] else LEVELS[2])


def ocean_block(resp: dict, cuts: dict) -> str:
    lines = ["", "Ta personnalité (Big Five, issue d'un vrai questionnaire IPIP) :"]
    for t in TRAITS:
        lv = level(resp["scores"][t], cuts[t])
        lines.append(f"- {TRAIT_LABEL[t]} : {lv} ({resp['scores'][t]:.1f}/5) : {DESCRIPTIONS[t][lv]}")
    lines.append("Laisse cette personnalité guider ton ton, ta longueur de réponse, "
                 "ton envie de discuter et tes réactions, sans jamais la nommer ni citer ces scores.")
    return "\n".join(lines)


def ocean_attrs(resp: dict, cuts: dict) -> dict[str, str]:
    return {TRAIT_KEY[t]: level(resp["scores"][t], cuts[t]) for t in TRAITS}


def ocean_record(resp: dict) -> dict:
    return {"source": "openpsychometrics BIG5", "row": resp["row"], "age": resp["age"],
            "sex": resp["sex"], "country": resp["country"], "scores": resp["scores"]}


def finalize(agents: list[dict], skip=("prenom", "nom")) -> None:
    """Recalcule identité, cluster et copies sur tous les attributs."""
    groups: dict[tuple, list[dict]] = {}
    for a in agents:
        key = tuple((k, v) for k, v in a["attributes"].items() if k not in skip)
        groups.setdefault(key, []).append(a)
    for key, members in groups.items():
        cid = "p" + hashlib.sha256("|".join(f"{k}={v}" for k, v in key).encode()).hexdigest()[:7]
        for k, a in enumerate(members, start=1):
            a["cluster_id"], a["copy_index"], a["copies"] = cid, k, len(members)
    for a in agents:
        a["identity_key"] = build_agents.identity_key(a["attributes"])
        a["stable_id"] = str(uuid.uuid5(build_agents.ID_NAMESPACE, a["identity_key"]))
    if len({a["identity_key"] for a in agents}) != len(agents):
        raise SystemExit("Identités non uniques : change la seed.")


def labels_for(base: dict | None) -> dict:
    labels = dict(base or {})
    labels["_comment"] = "Libellés de la GUI. Les traits OCEAN viennent de tools/build_ocean.py."
    for t in TRAITS:
        labels[TRAIT_KEY[t]] = TRAIT_LABEL[t]
    return labels


def write(out: Path, agents: list[dict], labels: dict, manifest: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    attrs = [k for k in agents[0]["attributes"] if k not in ("prenom", "nom")]
    with (out / "agents.jsonl").open("w", encoding="utf-8") as f:
        for a in agents:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    cols = ["id", "stable_id", "identity_key", "cluster_id", "copy_index", "copies",
            "prenom", "nom", *attrs, *(f"score_{t}" for t in TRAITS)]
    with (out / "agents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for a in agents:
            w.writerow([a["id"], a["stable_id"], a["identity_key"], a["cluster_id"],
                        a["copy_index"], a["copies"], a["prenom"], a["nom"],
                        *(a["attributes"][k] for k in attrs),
                        *(a["ocean"]["scores"][t] for t in TRAITS)])
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    profiles = Counter(a["cluster_id"] for a in agents)
    manifest.update({
        "n_agents": len(agents),
        "distinct_profiles": len(profiles),
        "exact_copies": len(agents) - len(profiles),
        "max_copies": max(profiles.values()),
    })
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"{out}/ : {len(agents)} agents, {len(profiles)} profils distincts")


def build_pure(resp: list[dict], cuts: dict, n: int, rng: random.Random,
               base_labels: dict) -> list[dict]:
    picked = rng.sample(resp, n)
    rows = [{"A1": SEX_TO_BASE[r["sex"]]} for r in picked]
    names = build_agents.assign_names(rows, base_labels, rng)
    agents = []
    for i, (r, (prenom, nom)) in enumerate(zip(picked, names, strict=True), start=1):
        attrs = {"sexe": r["sex"], "classe_age": r["age_class"], **ocean_attrs(r, cuts),
                 "prenom": prenom, "nom": nom}
        persona = (
            f"Tu es {prenom} {nom}, une personne réelle de {r['age']} ans ({r['sex']}). "
            "Tu réponds toujours en français, à la première personne, avec un ton naturel. "
            "Tu ne dis jamais que tu es une IA, un modèle de langage ou un agent synthétique. "
            "Pour une question sur ta vie, tu improvises une réponse plausible et cohérente "
            "avec ton âge et ta personnalité." + "\n" + ocean_block(r, cuts))
        agents.append({"id": i, "prenom": prenom, "nom": nom, "attributes": attrs,
                       "ocean": ocean_record(r), "persona": persona})
    return agents


def build_mix(base_agents: list[dict], resp: list[dict], cuts: dict,
              rng: random.Random) -> tuple[list[dict], Counter]:
    pools: dict[tuple[str, str], list[dict]] = {}
    for r in resp:
        pools.setdefault((r["sex"], r["age_class"]), []).append(r)
    for p in pools.values():
        rng.shuffle(p)
    used: set[int] = set()
    match = Counter()
    agents = []
    for a in base_agents:
        sex = BASE_SEX.get(a["attributes"].get("A1"), "")
        age = BASE_AGE.get(a["attributes"].get("A9"), "")
        chosen = None
        for kind, cands in (("sexe+âge", pools.get((sex, age), [])),
                            ("sexe", [r for (s, _), p in pools.items() if s == sex for r in p]),
                            ("aucun", resp)):
            chosen = next((r for r in cands if r["row"] not in used), None)
            if chosen:
                match[kind] += 1
                break
        if chosen is None:
            raise SystemExit("Plus aucun répondant disponible.")
        used.add(chosen["row"])
        new = {k: v for k, v in a.items() if k != "persona"}
        new["attributes"] = {**{k: v for k, v in a["attributes"].items()
                                if k not in ("prenom", "nom")},
                             **ocean_attrs(chosen, cuts),
                             "prenom": a["prenom"], "nom": a["nom"]}
        new["ocean"] = ocean_record(chosen)
        new["persona"] = a["persona"] + "\n" + ocean_block(chosen, cuts)
        agents.append(new)
    return agents, match


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="BIG5 data.csv (tabulé)")
    p.add_argument("--download", action="store_true", help="télécharge BIG5 dans --data")
    p.add_argument("--base", type=Path, default=ROOT / "agents" / "agents.jsonl")
    p.add_argument("--n", type=int, default=500, help="taille de agents_ocean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-ocean", type=Path, default=ROOT / "agents_ocean")
    p.add_argument("--out-mix", type=Path, default=ROOT / "agents_mix")
    args = p.parse_args()

    if args.download:
        download(args.data)
    if not args.data.exists():
        print(f"Données absentes : {args.data}\nLance : uv run python tools/build_ocean.py --download",
              file=sys.stderr)
        return 1
    resp = load_respondents(args.data)
    cuts = tertiles(resp)
    base_labels_path = ROOT / "agents" / "labels.json"
    base_labels = json.loads(base_labels_path.read_text(encoding="utf-8")) \
        if base_labels_path.exists() else {}
    common = {"tool": "build_ocean", "source": DATA_URL, "seed": args.seed,
              "respondents": len(resp),
              "tertiles": {t: list(c) for t, c in cuts.items()},
              "data_sha256": build_agents.file_sha256(args.data)}

    pure = build_pure(resp, cuts, args.n, random.Random(f"{args.seed}:ocean"), base_labels)
    finalize(pure)
    labels = labels_for(None)
    labels.update({"sexe": "sexe", "classe_age": "classe d'âge"})
    write(args.out_ocean, pure, labels, {**common, "dataset": "ocean"})

    base = [json.loads(line) for line in args.base.read_text(encoding="utf-8").splitlines() if line]
    mix, match = build_mix(base, resp, cuts, random.Random(f"{args.seed}:mix"))
    finalize(mix)
    write(args.out_mix, mix, labels_for(base_labels),
          {**common, "dataset": "mix", "base": str(args.base.relative_to(ROOT))
           if args.base.is_relative_to(ROOT) else str(args.base),
           "matching": dict(match)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
