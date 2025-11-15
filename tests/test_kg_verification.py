import json, os, tempfile
from pathlib import Path
from tcdfkg.kg.verification import KGVerifier

def _toy_schema():
    return {
        "machines": [{
            "name": "M1",
            "components": [{"name":"C1"}],
            "feature_types": [{"name":"A"}, {"name":"B"}]
        }],
        "rules": [{
            "name":"R1",
            "logic":[{"of_component":"C1","feature_type":"B"}]
        }],
        "events": [{
            "description":"E1",
            "rule_ref":"R1",
            "sources":[{"feature_type":"A"}]
        }]
    }

def test_kg_scores_basic():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "schema.json")
        with open(p, "w") as f: json.dump(_toy_schema(), f)
        ver = KGVerifier(p, alpha=0.5, beta=0.3, delta=0.2, kappa=0.7)

        meta = {
            "candidates":[(0,1), (1,0)],
            "type": {0:"A", 1:"B"}
        }
        scores = ver.score(meta)
        assert scores[(0,1)] > scores[(1,0)], "A -> B should have stronger KG support than B -> A"
        assert 0.0 <= scores[(0,1)] <= 1.0


def test_swat_schema_loads_and_scores():
    schema_path = Path(__file__).resolve().parents[1] / "data" / "kg" / "swat_schema.v0.2.json"
    ver = KGVerifier(str(schema_path))
    assert "Component::LIT-101" in ver.G.nodes
    assert "Feature::level_mm" in ver.G.nodes

    meta = {"candidates": [(0, 1)], "type": {0: "level_mm", 1: "flow_lpm"}}
    scores = ver.score(meta)
    assert (0, 1) in scores
    assert 0.0 <= scores[(0, 1)] <= 1.0


def test_invalid_procedure_output_raises():
    schema_path = Path(__file__).resolve().parents[1] / "data" / "kg" / "swat_schema.v0.2.json"
    data = json.loads(Path(schema_path).read_text())
    # Corrupt first procedure output with unknown actuator
    stage = data["plant"]["stages"][0]
    proc = stage["procedures"][0]
    proc["steps"][0]["outputs"][0] = "UNKNOWN:ON"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "schema.json"
        p.write_text(json.dumps(data))
        try:
            KGVerifier(str(p))
        except ValueError:
            pass
        else:
            assert False, "Expected ValueError for unknown actuator token"
