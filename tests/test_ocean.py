"""Tests de tools/build_ocean.py sur un petit fichier BIG5 synthétique."""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_ocean  # noqa: E402

HEADER = ["race", "age", "engnat", "gender", "hand", "source", "country"] + [
    f"{t}{k}" for t in "ENACO" for k in range(1, 11)]


def write_big5(path: Path, rows: list[dict]) -> None:
    lines = ["\t".join(HEADER)]
    for r in rows:
        lines.append("\t".join(str(r.get(h, 3)) for h in HEADER))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class OceanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scoring_reverses_negative_items(self):
        # Extraverti maximal : 5 aux items positifs, 1 aux items inversés.
        row = {"age": 30, "gender": 1, "country": "FR"}
        for k in range(1, 11):
            row[f"E{k}"] = 1 if k in build_ocean.REVERSED["E"] else 5
        write_big5(self.dir / "d.csv", [row])
        (r,) = build_ocean.load_respondents(self.dir / "d.csv")
        self.assertEqual(r["scores"]["E"], 5.0)
        self.assertEqual(r["scores"]["O"], 3.0)
        self.assertEqual((r["sex"], r["age_class"]), ("homme", "18 à 39 ans"))

    def test_filters_minors_missing_items_and_unknown_gender(self):
        rows = [{"age": 16, "gender": 1}, {"age": 30, "gender": 0},
                {"age": 30, "gender": 2, "O3": 0}, {"age": 70, "gender": 2}]
        write_big5(self.dir / "d.csv", rows)
        resp = build_ocean.load_respondents(self.dir / "d.csv")
        self.assertEqual([(r["sex"], r["age_class"]) for r in resp],
                         [("femme", "60 ans et plus")])

    def test_mix_keeps_base_attributes_and_matches_sex_age(self):
        base = [json.loads(line) for line in
                (ROOT / "agents" / "agents.jsonl").read_text(encoding="utf-8").splitlines()[:40]]
        rng = random.Random(1)
        resp = []
        for i in range(400):
            sex, age = rng.choice(["1", "2", "3"]), rng.choice([25, 45, 70])
            resp.append({"row": i, "age": age, "sex": build_ocean.SEX[sex],
                         "age_class": build_ocean.age_class(age), "country": "FR",
                         "scores": {t: rng.choice([1.5, 3.0, 4.5]) for t in build_ocean.TRAITS}})
        cuts = build_ocean.tertiles(resp)
        mix, match = build_ocean.build_mix(base, resp, cuts, random.Random(0))
        build_ocean.finalize(mix)
        self.assertEqual(match["sexe+âge"], len(base))
        rows = {r["row"] for r in resp}
        used = [a["ocean"]["row"] for a in mix]
        self.assertEqual(len(set(used)), len(used))          # tirage sans remise
        self.assertTrue(set(used) <= rows)
        for a, b in zip(base, mix, strict=True):
            for k, v in b["attributes"].items():
                if not k.startswith("OCEAN_"):
                    self.assertEqual(a["attributes"][k], v)  # marges inchangées
            self.assertEqual(build_ocean.BASE_SEX[a["attributes"]["A1"]], b["ocean"]["sex"])
            self.assertEqual(build_ocean.BASE_AGE[a["attributes"]["A9"]],
                             build_ocean.age_class(b["ocean"]["age"]))
            self.assertIn("Big Five", b["persona"])
        self.assertEqual(len({a["identity_key"] for a in mix}), len(mix))

    def test_built_datasets_are_consistent(self):
        for name in ("agents_ocean", "agents_mix"):
            path = ROOT / name / "agents.jsonl"
            if not path.exists():
                self.skipTest(f"{name} absent (lance tools/build_ocean.py)")
            agents = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(agents), 500)
            self.assertEqual(len({a["identity_key"] for a in agents}), 500)
            for a in agents:
                for t in build_ocean.TRAITS:
                    self.assertIn(a["attributes"][f"OCEAN_{t}"], build_ocean.LEVELS)
                    self.assertTrue(1 <= a["ocean"]["scores"][t] <= 5)
        base = {a["id"]: a for a in map(json.loads, (ROOT / "agents" / "agents.jsonl")
                                        .read_text(encoding="utf-8").splitlines())}
        for a in map(json.loads, (ROOT / "agents_mix" / "agents.jsonl")
                     .read_text(encoding="utf-8").splitlines()):
            for k in (f"A{i}" for i in range(12)):
                self.assertEqual(a["attributes"][k], base[a["id"]]["attributes"][k])


if __name__ == "__main__":
    unittest.main()
