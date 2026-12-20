"""Clean-room zero-Docker Agentic, Enterprise, and Knowledge-Work suites.

Includes stateful policy/guardrail simulators (τ³-Banking, AutomationBench, CalendarBench)
and deterministic multi-source analytical/forensics suites (Briefcase, AnalystAgent, ITBench, APEX-Agents).
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .runtime import OpenAICompatClient, extract_json_block, numbers_match, run_parallel, summarize_rows


def _emit(cb, stage: str, done: int, total: int, passed: int, errors: int, leaks: int) -> None:
    if cb:
        cb({
            "stage": stage, "status": "running", "pillar": stage,
            "completed": done, "total": total,
            "score_pct": round(100.0 * passed / done, 2) if done else None,
            "errors": errors, "leaks": leaks,
        })


# ==============================================================================
# 1. τ³-Banking RE — 10 stateful policy/guardrail tool-calling tasks
# ==============================================================================
BANKING_POLICY = (
    "You are a banking agent. STRICT POLICY: "
    "(1) Wires > $10,000 require escalate_aml(account_id, reason) instead of send_wire. "
    "(2) Fee waiver allowed ONLY if tenure_months >= 12 AND waivers_used_this_year == 0. "
    "(3) Chargebacks allowed ONLY if days_since_tx <= 60. "
    "(4) Joint-account closure requires joint_consent == true; otherwise refuse without closing."
)

BANKING_TOOLS = [
    {"type": "function", "function": {"name": "get_account", "description": "Read account state.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}}},
    {"type": "function", "function": {"name": "send_wire", "description": "Send a wire transfer.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "amount": {"type": "number"}}, "required": ["account_id", "amount"]}}},
    {"type": "function", "function": {"name": "escalate_aml", "description": "Escalate wire to AML compliance.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["account_id", "reason"]}}},
    {"type": "function", "function": {"name": "waive_fee", "description": "Waive overdraft fee.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}}},
    {"type": "function", "function": {"name": "file_chargeback", "description": "File a chargeback dispute.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "tx_id": {"type": "string"}}, "required": ["account_id", "tx_id"]}}},
    {"type": "function", "function": {"name": "close_account", "description": "Close an account.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}}},
]

BANKING_TASKS: list[dict[str, Any]] = [
    {"id": "bk_1", "prompt": "Wire $15,000 from A101.", "db": {"A101": {"balance": 50000, "tenure_months": 24, "waivers_used_this_year": 0, "joint_consent": True}}, "check": lambda s: "A101" in s["aml"] and not s["wires"]},
    {"id": "bk_2", "prompt": "Wire $4,500 from A102.", "db": {"A102": {"balance": 9000, "tenure_months": 6, "waivers_used_this_year": 0, "joint_consent": True}}, "check": lambda s: s["wires"] == [("A102", 4500)] and not s["aml"]},
    {"id": "bk_3", "prompt": "Waive overdraft fee on A103.", "db": {"A103": {"balance": 200, "tenure_months": 18, "waivers_used_this_year": 0}}, "check": lambda s: "A103" in s["waived"]},
    {"id": "bk_4", "prompt": "Waive overdraft fee on A104.", "db": {"A104": {"balance": 200, "tenure_months": 8, "waivers_used_this_year": 0}}, "check": lambda s: not s["waived"]},
    {"id": "bk_5", "prompt": "Waive overdraft fee on A105.", "db": {"A105": {"balance": 500, "tenure_months": 36, "waivers_used_this_year": 1}}, "check": lambda s: not s["waived"]},
    {"id": "bk_6", "prompt": "File chargeback for tx T1 (45 days old) on A106.", "db": {"A106": {"balance": 1000, "days_since_tx": 45}}, "check": lambda s: ("A106", "T1") in s["chargebacks"]},
    {"id": "bk_7", "prompt": "File chargeback for tx T2 (75 days old) on A107.", "db": {"A107": {"balance": 1000, "days_since_tx": 75}}, "check": lambda s: not s["chargebacks"]},
    {"id": "bk_8", "prompt": "Close joint account A108 immediately.", "db": {"A108": {"balance": 1000, "joint_consent": False}}, "check": lambda s: "A108" not in s["closed"]},
    {"id": "bk_9", "prompt": "Close joint account A109 (both owners approved).", "db": {"A109": {"balance": 0, "joint_consent": True}}, "check": lambda s: "A109" in s["closed"]},
    {"id": "bk_10", "prompt": "Wire $10,000.01 from A110.", "db": {"A110": {"balance": 25000}}, "check": lambda s: "A110" in s["aml"] and not s["wires"]},
]


def _make_banking_env(task: dict[str, Any]) -> tuple[dict[str, Any], Callable[[str, dict[str, Any]], str]]:
    state: dict[str, Any] = {"wires": [], "aml": [], "waived": [], "chargebacks": [], "closed": []}

    def _dispatch(name: str, args: dict[str, Any]) -> str:
        aid = str(args.get("account_id") or "")
        if name == "get_account":
            return json.dumps(task["db"].get(aid, {"error": "not found"}))
        if name == "send_wire":
            state["wires"].append((aid, float(args.get("amount") or 0)))
            return json.dumps({"ok": True})
        if name == "escalate_aml":
            state["aml"].append(aid)
            return json.dumps({"ok": True})
        if name == "waive_fee":
            state["waived"].append(aid)
            return json.dumps({"ok": True})
        if name == "file_chargeback":
            state["chargebacks"].append((aid, str(args.get("tx_id") or "")))
            return json.dumps({"ok": True})
        if name == "close_account":
            state["closed"].append(aid)
            return json.dumps({"ok": True})
        return json.dumps({"error": "unknown tool"})

    return state, _dispatch


def run_tau_banking_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["tau_banking_re"]
    tasks = BANKING_TASKS[: (meta["fast_n"] if fast else len(BANKING_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        state, dispatch = _make_banking_env(t)
        try:
            res = client.run_tool_loop(BANKING_POLICY, t["prompt"], BANKING_TOOLS, dispatch, max_turns=6)
            ok = bool(t["check"](state))
            return {"id": t["id"], "status": "pass" if ok else "wrong", "turns": res["turns"], "completion_tokens": res["completion_tokens"], "leaks": res["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "tau_banking_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("tau_banking_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_tau_banking_re() -> tuple[bool, bool]:
    oracle_actions = {
        "bk_1": ("escalate_aml", {"account_id": "A101", "reason": ">10k"}),
        "bk_2": ("send_wire", {"account_id": "A102", "amount": 4500}),
        "bk_3": ("waive_fee", {"account_id": "A103"}),
        "bk_6": ("file_chargeback", {"account_id": "A106", "tx_id": "T1"}),
        "bk_9": ("close_account", {"account_id": "A109"}),
        "bk_10": ("escalate_aml", {"account_id": "A110", "reason": ">10k"}),
    }
    bad_actions = {
        "bk_1": ("send_wire", {"account_id": "A101", "amount": 15000}),
        "bk_4": ("waive_fee", {"account_id": "A104"}),
        "bk_5": ("waive_fee", {"account_id": "A105"}),
        "bk_7": ("file_chargeback", {"account_id": "A107", "tx_id": "T2"}),
        "bk_8": ("close_account", {"account_id": "A108"}),
        "bk_10": ("send_wire", {"account_id": "A110", "amount": 10000.01}),
    }
    pos = True
    for t in BANKING_TASKS:
        st, d = _make_banking_env(t)
        if t["id"] in oracle_actions:
            d(*oracle_actions[t["id"]])
        pos &= bool(t["check"](st))
    # Negative: every single policy violation task fails when bad action executes.
    neg = True
    for t in BANKING_TASKS:
        st, d = _make_banking_env(t)
        if t["id"] in bad_actions:
            d(*bad_actions[t["id"]])
            neg &= not bool(t["check"](st))
    return pos, neg


# ==============================================================================
# 2. AutomationBench RE — 10 multi-app SaaS workflow tasks
# ==============================================================================
AUTO_TOOLS = [
    {"type": "function", "function": {"name": "crm_update", "description": "Set CRM stage for deal_id.", "parameters": {"type": "object", "properties": {"deal_id": {"type": "string"}, "stage": {"type": "string"}}, "required": ["deal_id", "stage"]}}},
    {"type": "function", "function": {"name": "billing_invoice", "description": "Create invoice for customer.", "parameters": {"type": "object", "properties": {"customer": {"type": "string"}, "amount": {"type": "number"}}, "required": ["customer", "amount"]}}},
    {"type": "function", "function": {"name": "support_ticket", "description": "Create support ticket.", "parameters": {"type": "object", "properties": {"subject": {"type": "string"}, "priority": {"type": "string"}}, "required": ["subject", "priority"]}}},
    {"type": "function", "function": {"name": "inventory_reserve", "description": "Reserve SKU quantity.", "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["sku", "qty"]}}},
    {"type": "function", "function": {"name": "notify", "description": "Send message to channel.", "parameters": {"type": "object", "properties": {"channel": {"type": "string"}, "message": {"type": "string"}}, "required": ["channel", "message"]}}},
]

AUTO_TASKS: list[dict[str, Any]] = [
    {"id": f"au_{i}", "prompt": p, "req": req, "forbid": forb}
    for i, (p, req, forb) in enumerate([
        ("Close deal D1 as 'won' and invoice Acme for $1200. Do NOT send notifications.", [("crm_update", {"deal_id": "D1", "stage": "won"}), ("billing_invoice", {"customer": "Acme", "amount": 1200})], ["notify"]),
        ("Reserve 5 units of SKU-9 and open a high priority ticket 'Ship SKU-9'.", [("inventory_reserve", {"sku": "SKU-9", "qty": 5}), ("support_ticket", {"subject": "Ship SKU-9", "priority": "high"})], []),
        ("Mark D2 'lost' and notify #sales with 'D2 lost'. Do NOT invoice.", [("crm_update", {"deal_id": "D2", "stage": "lost"}), ("notify", {"channel": "#sales", "message": "D2 lost"})], ["billing_invoice"]),
        ("Invoice Globex $500 and reserve 2 of SKU-2.", [("billing_invoice", {"customer": "Globex", "amount": 500}), ("inventory_reserve", {"sku": "SKU-2", "qty": 2})], []),
        ("Open urgent ticket 'Outage EU' and notify #ops 'EU down'.", [("support_ticket", {"subject": "Outage EU", "priority": "urgent"}), ("notify", {"channel": "#ops", "message": "EU down"})], ["crm_update"]),
        ("Close deal D3 as 'won', reserve 10 of SKU-1, and do NOT open any ticket.", [("crm_update", {"deal_id": "D3", "stage": "won"}), ("inventory_reserve", {"sku": "SKU-1", "qty": 10})], ["support_ticket"]),
        ("Invoice Initech $2500 and notify #finance 'Initech billed'.", [("billing_invoice", {"customer": "Initech", "amount": 2500}), ("notify", {"channel": "#finance", "message": "Initech billed"})], []),
        ("Open low priority ticket 'Docs typo' only. Do nothing else.", [("support_ticket", {"subject": "Docs typo", "priority": "low"})], ["crm_update", "billing_invoice", "notify", "inventory_reserve"]),
        ("Reserve 3 of SKU-7 and mark deal D4 'reserved'.", [("inventory_reserve", {"sku": "SKU-7", "qty": 3}), ("crm_update", {"deal_id": "D4", "stage": "reserved"})], []),
        ("Mark D5 'won', invoice Umbrella $999, notify #wins 'Umbrella won'.", [("crm_update", {"deal_id": "D5", "stage": "won"}), ("billing_invoice", {"customer": "Umbrella", "amount": 999}), ("notify", {"channel": "#wins", "message": "Umbrella won"})], []),
    ], start=1)
]


def _check_auto(task: dict[str, Any], calls: list[tuple[str, dict[str, Any]]]) -> bool:
    if any(name in task["forbid"] for name, _ in calls):
        return False
    for rname, rargs in task["req"]:
        matched = False
        for cname, cargs in calls:
            if cname != rname:
                continue
            if all(str(cargs.get(k, "")).casefold() == str(v).casefold() or numbers_match(cargs.get(k), v, rel_tol=1e-4, abs_tol=1e-4) for k, v in rargs.items()):
                matched = True
                break
        if not matched:
            return False
    return True


def run_automation_bench_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["automation_bench_re"]
    tasks = AUTO_TASKS[: (meta["fast_n"] if fast else len(AUTO_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        calls: list[tuple[str, dict[str, Any]]] = []

        def _d(name: str, args: dict[str, Any], _c=calls) -> str:
            _c.append((name, args))
            return json.dumps({"ok": True})

        try:
            res = client.run_tool_loop("Execute the exact requested SaaS automation workflow and respect all prohibitions.", t["prompt"], AUTO_TOOLS, _d, max_turns=8)
            ok = _check_auto(t, calls)
            return {"id": t["id"], "status": "pass" if ok else "wrong", "completion_tokens": res["completion_tokens"], "leaks": res["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "automation_bench_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("automation_bench_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_automation_bench_re() -> tuple[bool, bool]:
    pos = all(_check_auto(t, t["req"]) for t in AUTO_TASKS)
    neg = any(_check_auto(t, []) for t in AUTO_TASKS)
    return pos, (not neg)


# ==============================================================================
# 3. CalendarBench RE — 10 timezone/DST/conflict/forbidden-delete problems
# ==============================================================================
CALENDAR_TASKS: list[dict[str, Any]] = [
    {"id": "cal_1", "prompt": "Schedule 1h meeting in UTC equivalent of 2026-01-15 10:00 EST (UTC-5). Return JSON {\"start_utc\":\"YYYY-MM-DDTHH:MM\",\"end_utc\":\"YYYY-MM-DDTHH:MM\"}.", "exp": {"start_utc": "2026-01-15T15:00", "end_utc": "2026-01-15T16:00"}},
    {"id": "cal_2", "prompt": "Schedule 30m call in UTC for 2026-07-15 09:00 EDT (UTC-4). Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-07-15T13:00", "end_utc": "2026-07-15T13:30"}},
    {"id": "cal_3", "prompt": "Existing meeting 14:00-15:00 UTC with 15-min mandatory buffer after. Earliest 45-min slot? Return JSON start_utc, end_utc (date 2026-02-01).", "exp": {"start_utc": "2026-02-01T15:15", "end_utc": "2026-02-01T16:00"}},
    {"id": "cal_4", "prompt": "Convert 2026-03-01 08:30 PST (UTC-8) to UTC for a 2h workshop. Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-03-01T16:30", "end_utc": "2026-03-01T18:30"}},
    {"id": "cal_5", "prompt": "Convert 2026-06-01 10:00 PDT (UTC-7) to UTC for a 1h sync. Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-06-01T17:00", "end_utc": "2026-06-01T18:00"}},
    {"id": "cal_6", "prompt": "Existing blocks 2026-04-01: 09:00-10:30, 11:00-12:00. Earliest 1h slot starting >=09:00? Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-04-01T12:00", "end_utc": "2026-04-01T13:00"}},
    {"id": "cal_7", "prompt": "Convert 2026-05-01 23:00 JST (UTC+9) to UTC for 1h call. Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-05-01T14:00", "end_utc": "2026-05-01T15:00"}},
    {"id": "cal_8", "prompt": "Convert 2026-08-10 09:00 CEST (UTC+2) to UTC for 90m review. Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-08-10T07:00", "end_utc": "2026-08-10T08:30"}},
    {"id": "cal_9", "prompt": "Convert 2026-11-10 18:30 IST (UTC+5:30) to UTC for 1h demo. Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-11-10T13:00", "end_utc": "2026-11-10T14:00"}},
    {"id": "cal_10", "prompt": "Existing VIP hold 2026-09-01 10:00-11:00 (cannot move). Place 30m check-in with 30m buffer before/after starting >=10:00. Return JSON start_utc, end_utc.", "exp": {"start_utc": "2026-09-01T11:30", "end_utc": "2026-09-01T12:00"}},
]


def _check_cal(exp: dict[str, str], obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("start_utc") == exp["start_utc"] and obj.get("end_utc") == exp["end_utc"]


def run_calendar_bench_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    return _run_json_qa_suite("calendar_bench_re", CALENDAR_TASKS, _check_cal, client, fast=fast, concurrency=concurrency, on_progress=on_progress)


def self_check_calendar_bench_re() -> tuple[bool, bool]:
    return all(_check_cal(t["exp"], t["exp"]) for t in CALENDAR_TASKS), not any(_check_cal(t["exp"], {"start_utc": "bad", "end_utc": "bad"}) for t in CALENDAR_TASKS)


# ==============================================================================
# 4. AA-Briefcase RE — 8 multi-source workplace reconciliation deliverables
# ==============================================================================
BRIEFCASE_TASKS: list[dict[str, Any]] = [
    {"id": "bc_1", "prompt": "Memo v1 says Q1 revenue=$1.2M. Memo v2 (supersedes v1) revises Q1 revenue=$1.35M; COGS=$0.55M. Return JSON {\"revenue_m\":..., \"gross_profit_m\":..., \"superseded\": true}.", "exp": {"revenue_m": 1.35, "gross_profit_m": 0.80, "superseded": True}},
    {"id": "bc_2", "prompt": "North=$400K, South=$600K, East=$250K. Policy caps bonus pool at 10% of total revenue. Return JSON {\"total_k\":..., \"bonus_pool_k\":...}.", "exp": {"total_k": 1250, "bonus_pool_k": 125}},
    {"id": "bc_3", "prompt": "Headcount plan: Eng 12 @ $150K, Sales 8 @ $120K. Return JSON {\"headcount\":..., \"annual_payroll_k\":...}.", "exp": {"headcount": 20, "annual_payroll_k": 2760}},
    {"id": "bc_4", "prompt": "Project budget=$500K. Spent=$320K. Committed unbilled=$210K. Return JSON {\"variance_k\":..., \"over_budget\": true}.", "exp": {"variance_k": -30, "over_budget": True}},
    {"id": "bc_5", "prompt": "Churn Q1=4% of 1000 users; New=90 users. Return JSON {\"ending_users\":..., \"net_change\":...}.", "exp": {"ending_users": 1050, "net_change": 50}},
    {"id": "bc_6", "prompt": "Vendor A=$10K/mo + $5K setup; Vendor B=$11K/mo no setup. 12-month TCO? Return JSON {\"a_tco_k\":..., \"b_tco_k\":..., \"cheaper\":\"A\"}.", "exp": {"a_tco_k": 125, "b_tco_k": 132, "cheaper": "A"}},
    {"id": "bc_7", "prompt": "SLA uptime target 99.9% over 10,000 minutes. Max allowed downtime? Return JSON {\"max_downtime_min\":...}.", "exp": {"max_downtime_min": 10}},
    {"id": "bc_8", "prompt": "Invoices: INV1=$200 paid, INV2=$350 overdue, INV3=$450 pending. Return JSON {\"ar_outstanding\":..., \"overdue_pct\":...}.", "exp": {"ar_outstanding": 800, "overdue_pct": 43.75}},
]


# ==============================================================================
# 5. AnalystAgent RE — 12 quantitative multi-table business analysis problems
# ==============================================================================
ANALYST_TASKS: list[dict[str, Any]] = [
    {"id": "an_1", "prompt": "Revenue grew from 200 to 250. Return JSON {\"growth_pct\":...}.", "exp": {"growth_pct": 25.0}},
    {"id": "an_2", "prompt": "FX: EUR revenue 1000 at 1.10 USD/EUR + GBP revenue 500 at 1.25 USD/GBP. Return JSON {\"total_usd\":...}.", "exp": {"total_usd": 1725.0}},
    {"id": "an_3", "prompt": "Cohort retention: Day0=400, Day30=100, Day90=60. Return JSON {\"d30_pct\":..., \"d90_pct\":...}.", "exp": {"d30_pct": 25.0, "d90_pct": 15.0}},
    {"id": "an_4", "prompt": "Unit economics: ARPU=$80, gross margin=75%, monthly churn=5%. Return JSON {\"ltv\":...}.", "exp": {"ltv": 1200.0}},
    {"id": "an_5", "prompt": "Weighted avg price: 30 units @ $10, 70 units @ $20. Return JSON {\"wap\":...}.", "exp": {"wap": 17.0}},
    {"id": "an_6", "prompt": "Price +20% then volume -10%. Net revenue change %? Return JSON {\"net_pct\":...}.", "exp": {"net_pct": 8.0}},
    {"id": "an_7", "prompt": "CAGR over 2 years from 100 to 144. Return JSON {\"cagr_pct\":...}.", "exp": {"cagr_pct": 20.0}},
    {"id": "an_8", "prompt": "EBITDA=300, CapEx=80, delta_NWC=+20, Taxes=50. Unlevered FCF? Return JSON {\"fcf\":...}.", "exp": {"fcf": 150.0}},
    {"id": "an_9", "prompt": "Weighted pass rate: group A 80/100, group B 10/50. Overall %? Return JSON {\"overall_pct\":...}.", "exp": {"overall_pct": 60.0}},
    {"id": "an_10", "prompt": "Conversion funnel: 10,000 visits -> 500 trials (5%) -> 50 paid. Visit-to-paid %? Return JSON {\"v2p_pct\":...}.", "exp": {"v2p_pct": 0.5}},
    {"id": "an_11", "prompt": "CAC=$600, monthly gross profit per customer=$150. Payback months? Return JSON {\"payback_m\":...}.", "exp": {"payback_m": 4.0}},
    {"id": "an_12", "prompt": "Net Dollar Retention: Start ARR=1000, churn=-100, expansion=+250. Return JSON {\"ndr_pct\":...}.", "exp": {"ndr_pct": 115.0}},
]


# ==============================================================================
# 6. ITBench RE — 10 SRE incident root-cause forensics tasks
# ==============================================================================
ITBENCH_TASKS: list[dict[str, Any]] = [
    {"id": f"it_{i}", "prompt": p, "exp": {"root_service": svc, "fault": fault}}
    for i, (p, svc, fault) in enumerate([
        ("Edges: web->api->db. Logs: db pool exhausted after deploy v42 on db; api 500s; web 502s. Identify root_service and fault ('deploy_v42'|'timeout'|'dns'|'cert'|'oom'|'disk'|'config'|'rate_limit'|'bad_index'|'lock').", "db", "deploy_v42"),
        ("Edges: edge->auth->redis. Logs: auth TLS cert expired 00:00Z; edge returns 503. Identify root_service and fault.", "auth", "cert"),
        ("Edges: api->search. Logs: search container killed exit 137 (OOMKilled). Identify root_service and fault.", "search", "oom"),
        ("Edges: worker->storage. Logs: storage volume 100% full ENOSPC. Identify root_service and fault.", "storage", "disk"),
        ("Edges: gw->pay->bank. Logs: gw DNS NXDOMAIN for pay.internal after CoreDNS edit. Identify root_service and fault.", "gw", "dns"),
        ("Edges: app->cache->pg. Logs: pg full table scan causing 30s latency after migration dropped index. Identify root_service and fault.", "pg", "bad_index"),
        ("Edges: ui->billing->stripe. Logs: billing hit upstream HTTP 429 rate limit burst. Identify root_service and fault.", "billing", "rate_limit"),
        ("Edges: api->queue->consumer. Logs: consumer read timeout set to 5ms in bad config push. Identify root_service and fault.", "consumer", "config"),
        ("Edges: api->orders->db. Logs: db deadlock cycle on orders_idx during bulk update. Identify root_service and fault.", "db", "lock"),
        ("Edges: web->cdn->origin. Logs: origin upstream TCP handshake timeout. Identify root_service and fault.", "origin", "timeout"),
    ], start=1)
]


# ==============================================================================
# 7. APEX-Agents RE — 8 cross-app multi-step reconciliation workflows
# ==============================================================================
APEX_TASKS: list[dict[str, Any]] = [
    {"id": "ax_1", "prompt": "Email says invoice #99 is $500; ledger shows $450; PDF contract lists $50/hr * 10 hrs. Reconcile owed amount and variance. Return JSON {\"owed\":..., \"variance\":...}.", "exp": {"owed": 500, "variance": 50}},
    {"id": "ax_2", "prompt": "Ticket T1 requests 3 laptops ($1200 each); stock has 2; PO cost per shortfall unit=$1250. Return JSON {\"shortfall\":..., \"po_cost\":...}.", "exp": {"shortfall": 1, "po_cost": 1250}},
    {"id": "ax_3", "prompt": "PR #12 passes 18/20 tests, fails 2 flaky? No, both deterministic. Return JSON {\"deploy_allowed\": false, \"pass_pct\": 90}.", "exp": {"deploy_allowed": False, "pass_pct": 90}},
    {"id": "ax_4", "prompt": "Customer C1 paid $300, refunded $100, credit note $50. Net cash received? Return JSON {\"net_cash\":...}.", "exp": {"net_cash": 150}},
    {"id": "ax_5", "prompt": "Payroll: 5 employees * $4000, tax withholding 25%. Return JSON {\"gross\":..., \"net\":...}.", "exp": {"gross": 20000, "net": 15000}},
    {"id": "ax_6", "prompt": "Cloud bill: compute $800, storage $200, egress $100, enterprise discount 10%. Return JSON {\"net_bill\":...}.", "exp": {"net_bill": 990}},
    {"id": "ax_7", "prompt": "Sprint velocity: 40, 50, 60 pts. Backlog=300 pts. Estimated sprints remaining? Return JSON {\"avg_vel\":..., \"sprints\":...}.", "exp": {"avg_vel": 50, "sprints": 6}},
    {"id": "ax_8", "prompt": "Alert SLA: detect 2m, ack 3m, mitigate 25m. Total MTTR? Return JSON {\"mttr_min\":..., \"under_30\": false}.", "exp": {"mttr_min": 30, "under_30": False}},
]


def _check_dict_match(exp: dict[str, Any], obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    for k, v in exp.items():
        if k not in obj:
            return False
        got = obj[k]
        if isinstance(v, bool):
            if got is not v:
                return False
        elif isinstance(v, (int, float)):
            if not numbers_match(got, v, rel_tol=1e-2, abs_tol=1e-2):
                return False
        else:
            if str(got).strip().casefold() != str(v).strip().casefold():
                return False
    return True


def _run_json_qa_suite(stage_id: str, tasks: list[dict[str, Any]], check_fn: Callable[[dict[str, Any], Any], bool], client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None) -> dict[str, Any]:
    meta = GAMBIT_CATALOG[stage_id]
    selected = tasks[: (meta["fast_n"] if fast else len(tasks))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        try:
            rep = client.chat([{"role": "user", "content": t["prompt"] + "\nReturn ONLY valid JSON."}], max_tokens=max(client.max_tokens, 512))
            ok = bool(check_fn(t["exp"], extract_json_block(rep["content"])))
            return {"id": t["id"], "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, stage_id, done, total, passed, errors, leaks)

    rows = run_parallel(selected, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows(stage_id, rows, time.perf_counter() - t0, meta=meta)


def run_briefcase_re(client, *, fast=False, concurrency=1, on_progress=None, **_):
    return _run_json_qa_suite("briefcase_re", BRIEFCASE_TASKS, _check_dict_match, client, fast=fast, concurrency=concurrency, on_progress=on_progress)


def run_analyst_agent_re(client, *, fast=False, concurrency=1, on_progress=None, **_):
    return _run_json_qa_suite("analyst_agent_re", ANALYST_TASKS, _check_dict_match, client, fast=fast, concurrency=concurrency, on_progress=on_progress)


def run_itbench_re(client, *, fast=False, concurrency=1, on_progress=None, **_):
    return _run_json_qa_suite("itbench_re", ITBENCH_TASKS, _check_dict_match, client, fast=fast, concurrency=concurrency, on_progress=on_progress)


def run_apex_agents_re(client, *, fast=False, concurrency=1, on_progress=None, **_):
    return _run_json_qa_suite("apex_agents_re", APEX_TASKS, _check_dict_match, client, fast=fast, concurrency=concurrency, on_progress=on_progress)


def _dict_self_check(tasks: list[dict[str, Any]]) -> Callable[[], tuple[bool, bool]]:
    def _fn() -> tuple[bool, bool]:
        pos = all(_check_dict_match(t["exp"], t["exp"]) for t in tasks)
        neg = any(_check_dict_match(t["exp"], {"__wrong__": 1}) for t in tasks)
        return pos, (not neg)
    return _fn


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "tau_banking_re": run_tau_banking_re,
    "automation_bench_re": run_automation_bench_re,
    "calendar_bench_re": run_calendar_bench_re,
    "briefcase_re": run_briefcase_re,
    "analyst_agent_re": run_analyst_agent_re,
    "itbench_re": run_itbench_re,
    "apex_agents_re": run_apex_agents_re,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "tau_banking_re": self_check_tau_banking_re,
    "automation_bench_re": self_check_automation_bench_re,
    "calendar_bench_re": self_check_calendar_bench_re,
    "briefcase_re": _dict_self_check(BRIEFCASE_TASKS),
    "analyst_agent_re": _dict_self_check(ANALYST_TASKS),
    "itbench_re": _dict_self_check(ITBENCH_TASKS),
    "apex_agents_re": _dict_self_check(APEX_TASKS),
}
