import unittest
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from evaluate_specialists import (LABELS, OPPONENTS, SEEDS, load, ROOT, check_block,
                                   suite_config, atomic_json, summary, validate_reference)

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def teams(row, hashes):
    for role in ("agent", "opponent"):
        seed = row[role+"_team_seed"];h = row[role+"_team_hash"]
        require(hashes.setdefault(seed,h)==h,"Team mismatch")
def repeats(a,b):
    require(all(a[k]==b[k] for k in ("steps","turns","reward","result","trajectory_hash")),"Repeat mismatch")

class Tests(unittest.TestCase):
    def setUp(self):
        self.m = load(ROOT / "specialist_eval_manifest.json")
        ref = self.m["reference"]["blocks"]["1:30"]
        self.sc = dict(master_seed=20261215, generation=1, scenario_index=30, **ref["scenario"])
        self.sc["policy_seed"] = int(self.sc["policy_seed"])
        self.sc["opponent_seed"] = int(self.sc["opponent_seed"])
        self.sc["team_p1_seed"],self.sc["team_p2_seed"]=list(ref["teams"])
        label = LABELS[0]
        self.c = dict(labels=[label],repeat=2,training_seed=42,opponent="heuristic",
                        deterministic=False,models={label:{"checkpoint_sha256":"test","additional_steps":131072}})
        self.p = SimpleNamespace(validate_team_mapping=teams,validate_repeat=repeats)
        self.rows = []
        for o in ("A","B"):
            seeds=list(ref["teams"])
            if o=="B":seeds.reverse()
            for rep in (1,2):
                r={k:self.sc[k] for k in ("master_seed","generation","scenario_index","scenario_id","battle_seed","policy_seed","opponent_seed")}
                r.update(model=label,group="specialist",checkpoint_stage="final",training_generation=1,
                         orientation=o,repeat=rep,ticket_id=str(len(self.rows)),training_seed=42,
                         opponent="heuristic",deterministic=False,model_sha256="test",additional_steps=131072,
                         agent_team_seed=seeds[0],opponent_team_seed=seeds[1],agent_team_hash=ref["teams"][seeds[0]],
                         opponent_team_hash=ref["teams"][seeds[1]],result="win",win=1,turns=20,audit_turns=20,
                         turn_validation="exact",steps=27,reward=1.,trajectory_hash="trace")
                self.rows.append(r)
    def check(self,r):check_block(r,self.sc,self.c,self.p,self.m)
    def test_manifest(self):
        self.assertEqual({(x["seed"], x["label"]) for x in self.m["models"]},{(s,l) for s in SEEDS for l in LABELS})
        self.assertEqual(len(self.m["models"]),27)
        self.assertEqual(len(self.m["reference"]["blocks"]),90)
    def test_valid(self):
        self.check(self.rows)
        self.assertEqual(sum(s["battles"] for s in summary(self.rows)),2)
    def test_resume(self):
        with TemporaryDirectory() as t:
            p=Path(t)/"block.json"
            atomic_json(p,self.rows)
            self.check(load(p))
    def test_missing(self):
        with self.assertRaises(RuntimeError):self.check(self.rows[:-1])
    def test_repeat(self):
        r=deepcopy(self.rows);r[1]["steps"]+=1
        with self.assertRaises(RuntimeError):self.check(r)
    def test_model(self):
        r=deepcopy(self.rows);r[0]["model_sha256"]="bad"
        with self.assertRaises(RuntimeError):self.check(r)
    def test_reference(self):
        r=deepcopy(self.rows)
        for row in r:
            for role in ("agent","opponent"):
                row[role+"_team_hash"]="wrong_"+row[role+"_team_hash"]
        with self.assertRaises(RuntimeError):self.check(r)
    def test_suite(self):
        c=dict(training_seed=42,opponent=OPPONENTS[0],gens=list(range(1,10)),labels=list(LABELS),
               scenarios=10,start_index=30,master_seed=20261215,repeat=1,deterministic=False)
        self.assertTrue(suite_config(c,self.m))
        c["repeat"]=2;self.assertFalse(suite_config(c,self.m))
if __name__=="__main__":unittest.main()
