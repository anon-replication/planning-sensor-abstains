"""E2 (ICAPS-27 study) world: e1v2's pipeline with plant X's demand above nominal. DRAFT.

Everything is e1v2's (`e1v2_world`): two plants, weeks 40-49, nominal capacity 1,000 units
per week, the authenticated capacity master, L3's span policy with the supplier portal above
planner e-mail, and the text snapshot L1 receives. One change: plant X's weekly demand is
DEMAND = 1,200 units, so capacity above nominal is output the plan can use.
"""

from __future__ import annotations

from dsoi.context import VersionVector
from dsoi.experiments.e1v2_notices import HORIZON, NOMINAL, Case
from dsoi.experiments.e1v2_world import (
    EMAIL,
    MASTER,
    PLANNER,
    SUPPLIER,
    T_DECIDE,
    T_LOAD,
    messages,
    schema,
    sha,
    snapshot_text,
    state_of,
)
from dsoi.scenarios import REPO_ROOT, VERSIONS_FILE, Scenario, build_pipeline, delta_from_spec

DEMAND = 1200.0

__all__ = ["DEMAND", "T_DECIDE", "messages", "pipeline", "scenario", "schema", "sha",
           "snapshot_text", "state_of"]


def scenario(case: Case) -> Scenario:
    spec = {
        "id": "E2", "model": "capacity_plan",
        "world": {"plant": "X", "horizon": list(HORIZON), "nominal_capacity": NOMINAL,
                  "demand_per_week": DEMAND, "erp_source_id": MASTER,
                  "true_capacity": case.true_capacity("plant:X")},
        "source_priority": {SUPPLIER: 2, PLANNER: 1},
        "times": {"erp_load": T_LOAD, "decide": T_DECIDE},
    }
    return Scenario(REPO_ROOT / "scenarios", spec)


def pipeline(case: Case, gate, interpreter, nu_i: str):
    """The e1v2 case pipeline (corrected source priorities) with E2's scenario."""
    scn = scenario(case)
    versions = VersionVector.load(VERSIONS_FILE).bump(interpreter=nu_i)
    p = build_pipeline(scn, gate, interpreter, versions, resolution="span")
    p.state.source_priority = {**p.state.source_priority, EMAIL: 1}
    y = [{"op": "assert", "subject": "plant:Y", "predicate": "capacity", "value": NOMINAL,
          "unit": "units/week", "valid_from": HORIZON[0], "valid_to": HORIZON[-1] + 1}]
    p.ingest_record(delta_from_spec(y, MASTER), T_LOAD + 0.25, MASTER)
    p.schema = schema()
    return scn, p
