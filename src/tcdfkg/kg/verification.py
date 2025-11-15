import json
import math
import warnings
from typing import Any, Dict, List, Tuple

import networkx as nx

class KGVerifier:
    """
    Tính S_KG(i->j) = α S_struct + β S_type + δ S_rule.
    Parsed theo format schema đã trích xuất (machines/components/feature_types/rules/events). 
    """
    def __init__(self, schema_path: str, alpha=0.5, beta=0.3, delta=0.2, kappa=0.7, rho_rule=0.2):
        self.alpha, self.beta, self.delta, self.kappa, self.rho_rule = alpha, beta, delta, kappa, rho_rule
        with open(schema_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.schema = self._normalize_schema(raw)
        self.G = self._build_graph(self.schema)

    # ------------------------------------------------------------------
    # Normalization layer
    # ------------------------------------------------------------------
    def _normalize_schema(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize different schema layouts to the internal format.

        Currently supports the SWaT KG v0.2 structure in addition to the
        original simple schema.  If a ``plant`` key is detected, the schema
        is assumed to be in SWaT format and is adapted accordingly.
        """

        if "plant" in raw:  # SWaT KG v0.2
            return self._adapt_swat_v02(raw)
        return raw

    def _adapt_swat_v02(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Adapter for SWaT KG v0.2 schema structure."""

        plant = raw.get("plant", {})

        machines: List[Dict[str, Any]] = []
        sensors: Dict[str, Dict[str, Any]] = {}
        actuators: Dict[str, Dict[str, Any]] = {}

        for stage in plant.get("stages", []) or []:
            for unit in stage.get("units", []) or []:
                comps: List[Dict[str, Any]] = []
                ftypes: List[str] = []

                for c in unit.get("components", []) or []:
                    cid = c.get("id")
                    if cid:
                        comps.append({"name": cid})

                for s in unit.get("sensors", []) or []:
                    sid = s.get("id")
                    if sid:
                        sensors[sid] = s
                        comps.append({"name": sid})
                        ft = s.get("feature_type")
                        if ft and ft not in ftypes:
                            ftypes.append(ft)

                for a in unit.get("actuators", []) or []:
                    aid = a.get("id")
                    if aid:
                        actuators[aid] = a
                        comps.append({"name": aid})

                machines.append({
                    "name": unit.get("id"),
                    "components": comps,
                    "feature_types": [{"name": ft} for ft in ftypes],
                })

        setpoints = {sp.get("id"): sp for sp in raw.get("setpoints", []) or [] if sp.get("id")}

        rules: List[Dict[str, Any]] = []
        emit_map: Dict[str, str] = {}
        for r in raw.get("rules", []) or []:
            rname = r.get("id")
            logic: List[Dict[str, Any]] = []
            for lg in r.get("logic", []) or []:
                sp_id = lg.get("ref_setpoint")
                sp = setpoints.get(sp_id)
                if sp:
                    comp = sp.get("applies_to")
                    ft = sp.get("feature_type")
                    logic.append({"of_component": comp, "feature_type": ft})
            rules.append({"name": rname, "logic": logic})
            emit = r.get("on_true", {}).get("emit_event")
            if emit and rname:
                emit_map[emit] = rname

        events: List[Dict[str, Any]] = []
        for ev in raw.get("events", []) or []:
            ev_id = ev.get("id")
            rref = emit_map.get(ev_id)
            if not rref:
                continue
            # feature types from associated rule logic
            srcs: List[Dict[str, str]] = []
            for rl in rules:
                if rl["name"] == rref:
                    for lg in rl.get("logic", []):
                        ft = lg.get("feature_type")
                        if ft:
                            srcs.append({"feature_type": ft})
                    break
            events.append({"description": ev_id, "rule_ref": rref, "sources": srcs})

        # Validate procedure references
        self._validate_procedures(plant, sensors, actuators, setpoints)

        return {"machines": machines, "rules": rules, "events": events}

    def _validate_procedures(
        self,
        plant: Dict[str, Any],
        sensors: Dict[str, Dict[str, Any]],
        actuators: Dict[str, Dict[str, Any]],
        setpoints: Dict[str, Dict[str, Any]],
    ) -> None:
        """Validate tokens used in procedure steps."""

        for stage in plant.get("stages", []) or []:
            for proc in stage.get("procedures", []) or []:
                for step in proc.get("steps", []) or []:
                    for out in step.get("outputs", []) or []:
                        if ":" not in out:
                            warnings.warn(f"Unrecognized procedure output token: {out}")
                            continue
                        aid, state = out.split(":", 1)
                        if aid not in actuators:
                            raise ValueError(f"Unknown actuator in procedure output: {aid}")
                        allowed = set((actuators[aid].get("state") or "").split("|"))
                        if state not in allowed:
                            raise ValueError(
                                f"Invalid state '{state}' for actuator '{aid}'"
                            )

                    for inp in step.get("inputs", []) or []:
                        if inp.startswith("SP."):
                            if inp not in setpoints:
                                raise ValueError(
                                    f"Unknown setpoint reference in procedure input: {inp}"
                                )
                        elif inp.startswith("SPEC."):
                            parts = inp.split(".")
                            if len(parts) < 2 or parts[1] not in sensors:
                                raise ValueError(
                                    f"Unknown sensor in SPEC token: {inp}"
                                )
                        else:
                            warnings.warn(
                                f"Unrecognized procedure input token: {inp}",
                                RuntimeWarning,
                            )

    def _build_graph(self, s: Dict[str, Any]) -> nx.DiGraph:
        G = nx.DiGraph()
        # Nodes
        for m in s.get("machines", []):
            for c in m.get("components", []):
                cname = c.get("name"); 
                if cname: G.add_node(f"Component::{cname}")
            for ft in m.get("feature_types", []):
                fname = ft.get("name"); 
                if fname: G.add_node(f"Feature::{fname}")
            # weak links component->feature (đồng máy)
            for c in m.get("components", []):
                for ft in m.get("feature_types", []):
                    if c.get("name") and ft.get("name"):
                        G.add_edge(f"Component::{c['name']}", f"Feature::{ft['name']}")
        for r in s.get("rules", []):
            rname = r.get("name"); 
            if rname: G.add_node(f"Rule::{rname}")
            for lg in r.get("logic", []):
                comp = lg.get("of_component"); ftype = lg.get("feature_type")
                if comp: G.add_node(f"Component::{comp}")
                if ftype: G.add_node(f"Feature::{ftype}")
                if comp and ftype:
                    G.add_edge(f"Rule::{rname}", f"Feature::{ftype}")
                    G.add_edge(f"Component::{comp}", f"Feature::{ftype}")
        for ev in s.get("events", []):
            rule_ref = ev.get("rule_ref")
            if rule_ref:
                G.add_node(f"Rule::{rule_ref}")
                for src in ev.get("sources", []):
                    ft = src.get("feature_type")
                    if ft:
                        G.add_node(f"Feature::{ft}")
                        G.add_edge(f"Feature::{ft}", f"Rule::{rule_ref}")  # feature triggers rule
        return G

    def _s_struct(self, type_i: str, type_j: str) -> float:
        u, v = f"Feature::{type_i}", f"Feature::{type_j}"
        if u not in self.G or v not in self.G: return 0.0
        try:
            d = nx.shortest_path_length(self.G, u, v)
            return math.exp(-self.kappa * d)
        except nx.NetworkXNoPath:
            return 0.0

    def _s_type(self, type_i: str, type_j: str) -> float:
        if not type_i or not type_j: return 0.5
        return 1.0 if type_i == type_j else 0.5

    def _s_rule(self, type_i: str, type_j: str) -> float:
        Ui, Uj = f"Feature::{type_i}", f"Feature::{type_j}"
        rules_i = {n for n in self.G.predecessors(Ui) if str(n).startswith("Rule::")} if Ui in self.G else set()
        rules_j = {n for n in self.G.predecessors(Uj) if str(n).startswith("Rule::")} if Uj in self.G else set()
        if rules_i & rules_j:  # cùng rule nhưng không chỉ hướng rõ
            return self.rho_rule
        return 0.0

    def score(self, meta: Dict[str, Any]) -> Dict[Tuple[int,int], float]:
        out = {}
        types = meta.get("type", {})
        for (i, j) in meta.get("candidates", []):
            ti, tj = types.get(i, ""), types.get(j, "")
            s = ( self.alpha * self._s_struct(ti, tj)
                + self.beta  * self._s_type(ti, tj)
                + self.delta * self._s_rule(ti, tj) )
            out[(i, j)] = float(s)
        return out
