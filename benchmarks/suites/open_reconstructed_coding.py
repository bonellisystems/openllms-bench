"""Clean-room zero-Docker Coding, Terminal, Science, Physics, CritPt, and TinkerBench suites.

Every task has deterministic verification plus a positive oracle and negative control in SELF_CHECKS.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .runtime import (
    OpenAICompatClient,
    SafeWorkspace,
    extract_code_block,
    extract_json_block,
    numbers_match,
    run_isolated_python,
    run_parallel,
    summarize_rows,
)


def _emit(cb, stage: str, done: int, total: int, passed: int, errors: int, leaks: int) -> None:
    if cb:
        cb({
            "stage": stage, "status": "running", "pillar": stage,
            "completed": done, "total": total,
            "score_pct": round(100.0 * passed / done, 2) if done else None,
            "errors": errors, "leaks": leaks,
        })


# ==============================================================================
# 1. FrontierCode RE — 10 multi-file Python bug-fix & feature-patch tasks
# ==============================================================================
FRONTIER_CODE_TASKS: list[dict[str, Any]] = [
    {
        "id": "fc_lru_ttl",
        "files": {
            "cache.py": "from collections import OrderedDict\n\nclass LRUTTLCache:\n    def __init__(self, cap, now_fn):\n        self.cap = cap\n        self.now = now_fn\n        self.data = OrderedDict()\n    def get(self, key):\n        if key not in self.data:\n            return None\n        val, exp = self.data[key]\n        return val\n    def set(self, key, val, ttl):\n        self.data[key] = (val, self.now() + ttl)\n        if len(self.data) > self.cap:\n            self.data.popitem(last=False)\n",
        },
        "task": "Fix cache.py so: (1) get() expires entries where now() >= exp (deleting them and returning None), (2) get() refreshes LRU recency, (3) set() updates existing key recency without unnecessary eviction, and (4) set() purges expired entries before evicting the least recently used live entry.",
        "test": "from cache import LRUTTLCache\nt = [0]\nc = LRUTTLCache(2, lambda: t[0])\nc.set('a', 1, 5); c.set('b', 2, 10)\nassert c.get('a') == 1\nc.set('c', 3, 10)\nassert c.get('b') is None and c.get('a') == 1 and c.get('c') == 3\nt[0] = 5\nassert c.get('a') is None\nc.set('d', 4, 10)\nassert c.get('c') == 3 and c.get('d') == 4\nprint('OK')\n",
        "oracle": {
            "cache.py": "from collections import OrderedDict\n\nclass LRUTTLCache:\n    def __init__(self, cap, now_fn):\n        self.cap = cap\n        self.now = now_fn\n        self.data = OrderedDict()\n    def _purge(self):\n        now = self.now()\n        dead = [k for k, (_, e) in self.data.items() if now >= e]\n        for k in dead:\n            del self.data[k]\n    def get(self, key):\n        if key not in self.data:\n            return None\n        val, exp = self.data[key]\n        if self.now() >= exp:\n            del self.data[key]\n            return None\n        self.data.move_to_end(key)\n        return val\n    def set(self, key, val, ttl):\n        self._purge()\n        if key in self.data:\n            self.data.move_to_end(key)\n            self.data[key] = (val, self.now() + ttl)\n            return\n        while len(self.data) >= self.cap and self.cap > 0:\n            self.data.popitem(last=False)\n        if self.cap > 0:\n            self.data[key] = (val, self.now() + ttl)\n",
        },
    },
    {
        "id": "fc_interval_merge",
        "files": {
            "intervals.py": "def merge_intervals(spans):\n    if not spans:\n        return []\n    out = [list(spans[0])]\n    for s, e in spans[1:]:\n        if s < out[-1][1]:\n            out[-1][1] = e\n        else:\n            out.append([s, e])\n    return [tuple(x) for x in out]\n",
        },
        "task": "Fix intervals.py so merge_intervals handles unsorted input, touching endpoints (s <= prev_end), and nested spans (never shrinking end). Also add subtract_interval(spans, cut) returning remaining sorted disjoint tuples.",
        "test": "from intervals import merge_intervals, subtract_interval\nassert merge_intervals([(5,10),(1,3),(2,6),(10,12),(15,20),(16,18)]) == [(1,12),(15,20)]\nassert merge_intervals([]) == []\nassert subtract_interval([(1,10),(15,20)], (4,17)) == [(1,4),(17,20)]\nassert subtract_interval([(1,5)], (1,5)) == []\nprint('OK')\n",
        "oracle": {
            "intervals.py": "def merge_intervals(spans):\n    if not spans:\n        return []\n    ordered = sorted((s, e) for s, e in spans if s <= e)\n    out = [list(ordered[0])]\n    for s, e in ordered[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return [tuple(x) for x in out]\n\ndef subtract_interval(spans, cut):\n    cs, ce = cut\n    res = []\n    for s, e in merge_intervals(spans):\n        if ce <= s or cs >= e:\n            res.append((s, e))\n        else:\n            if s < cs:\n                res.append((s, cs))\n            if ce < e:\n                res.append((ce, e))\n    return res\n",
        },
    },
    {
        "id": "fc_json_pointer",
        "files": {
            "jptr.py": "def get_ptr(doc, ptr):\n    if ptr == '':\n        return doc\n    cur = doc\n    for part in ptr.lstrip('/').split('/'):\n        cur = cur[part]\n    return cur\n",
        },
        "task": "Fix jptr.py to conform to RFC 6901: unescape ~1 -> '/' then ~0 -> '~', support list indexing (rejecting leading zeros like '01' and '-'), reject pointers not starting with '/' (unless empty), and raise KeyError/IndexError/ValueError on invalid paths.",
        "test": "from jptr import get_ptr\ndoc = {'a/b': {'m~n': [10, 20]}, '': 99}\nassert get_ptr(doc, '') is doc\nassert get_ptr(doc, '/') == 99\nassert get_ptr(doc, '/a~1b/m~0n/1') == 20\nfor bad in ('a', '/a~1b/m~0n/01', '/a~1b/m~0n/-'):\n    try:\n        get_ptr(doc, bad); assert False\n    except (KeyError, IndexError, ValueError):\n        pass\nprint('OK')\n",
        "oracle": {
            "jptr.py": "def get_ptr(doc, ptr):\n    if ptr == '':\n        return doc\n    if not ptr.startswith('/'):\n        raise ValueError('Pointer must start with /')\n    cur = doc\n    for raw in ptr[1:].split('/'):\n        tok = raw.replace('~1', '/').replace('~0', '~')\n        if isinstance(cur, list):\n            if tok == '-' or (len(tok) > 1 and tok.startswith('0')) or not tok.isdigit():\n                raise ValueError(f'Invalid list index: {tok}')\n            cur = cur[int(tok)]\n        elif isinstance(cur, dict):\n            cur = cur[tok]\n        else:\n            raise KeyError(tok)\n    return cur\n",
        },
    },
    {
        "id": "fc_semver",
        "files": {
            "semver.py": "def max_satisfying(versions, constraint):\n    return max(versions)\n",
        },
        "task": "Implement parse_ver(v) and max_satisfying(versions, constraint) supporting caret (^1.2.3), tilde (~1.2.3), >=, >, <=, <, ==, space-separated AND ranges, returning the highest matching version string or None. For ^0.2.3, upper bound is <0.3.0; for ^0.0.3, <0.0.4.",
        "test": "from semver import max_satisfying\nvs = ['0.0.3','0.0.4','0.2.3','0.2.9','0.3.0','1.2.3','1.2.9','1.5.0','2.0.0']\nassert max_satisfying(vs, '^1.2.3') == '1.5.0'\nassert max_satisfying(vs, '~1.2.3') == '1.2.9'\nassert max_satisfying(vs, '^0.2.3') == '0.2.9'\nassert max_satisfying(vs, '^0.0.3') == '0.0.3'\nassert max_satisfying(vs, '>=1.2.0 <2.0.0') == '1.5.0'\nassert max_satisfying(vs, '>=3.0.0') is None\nprint('OK')\n",
        "oracle": {
            "semver.py": "def parse_ver(v):\n    return tuple(int(x) for x in v.strip().lstrip('v').split('.'))\n\ndef _match_one(t, tok):\n    if tok.startswith('^'):\n        b = parse_ver(tok[1:])\n        hi = (b[0]+1,0,0) if b[0]>0 else ((0,b[1]+1,0) if b[1]>0 else (0,0,b[2]+1))\n        return b <= t < hi\n    if tok.startswith('~'):\n        b = parse_ver(tok[1:])\n        return b <= t < (b[0], b[1]+1, 0)\n    for op, fn in (('>=', lambda a,b:a>=b), ('<=', lambda a,b:a<=b), ('==', lambda a,b:a==b), ('>', lambda a,b:a>b), ('<', lambda a,b:a<b)):\n        if tok.startswith(op):\n            return fn(t, parse_ver(tok[len(op):]))\n    return t == parse_ver(tok)\n\ndef max_satisfying(versions, constraint):\n    toks = [x for x in constraint.split() if x]\n    good = [(parse_ver(v), v) for v in versions if all(_match_one(parse_ver(v), tok) for tok in toks)]\n    return max(good)[1] if good else None\n",
        },
    },
    {
        "id": "fc_dag_topo",
        "files": {
            "dag.py": "def topo_order(nodes, edges):\n    return list(nodes)\n",
        },
        "task": "Implement lex-smallest Kahn topological sort topo_order(nodes, edges) where each (u, v) means u must precede v. Raise ValueError on any cycle or edge referencing unknown nodes.",
        "test": "from dag import topo_order\nassert topo_order(['c','a','b','d'], [('c','a'),('b','a'),('a','d')]) == ['b','c','a','d']\ntry:\n    topo_order(['a','b'], [('a','b'),('b','a')]); assert False\nexcept ValueError:\n    pass\ntry:\n    topo_order(['a'], [('a','z')]); assert False\nexcept ValueError:\n    pass\nprint('OK')\n",
        "oracle": {
            "dag.py": "import heapq\n\ndef topo_order(nodes, edges):\n    nset = set(nodes)\n    indeg = {n: 0 for n in nset}\n    adj = {n: [] for n in nset}\n    for u, v in edges:\n        if u not in nset or v not in nset:\n            raise ValueError('Unknown node')\n        adj[u].append(v)\n        indeg[v] += 1\n    h = [n for n, d in indeg.items() if d == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h)\n        out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                heapq.heappush(h, v)\n    if len(out) != len(nset):\n        raise ValueError('Cycle detected')\n    return out\n",
        },
    },
    {
        "id": "fc_rate_limiter",
        "files": {
            "limiter.py": "class TokenBucket:\n    def __init__(self, rate, burst, now_fn):\n        self.rate = rate; self.burst = burst; self.tokens = burst; self.now = now_fn\n    def allow(self, cost=1):\n        if self.tokens >= cost:\n            self.tokens -= cost; return True\n        return False\n",
        },
        "task": "Fix TokenBucket so tokens refill continuously at rate tok/s capped at burst, allow(cost) rejects cost > burst and returns False without deducting if insufficient, and wait_time(cost) returns seconds needed until cost tokens are available (0.0 if ready, math.inf if cost > burst).",
        "test": "import math\nfrom limiter import TokenBucket\nt = [0.0]\nb = TokenBucket(2.0, 4.0, lambda: t[0])\nassert b.allow(3) is True\nassert b.allow(2) is False\nassert math.isclose(b.wait_time(2), 0.5, abs_tol=1e-6)\nt[0] = 0.5\nassert b.allow(2) is True\nassert math.isinf(b.wait_time(5))\nt[0] = 100.0\nassert b.allow(4) is True and b.allow(1) is False\nprint('OK')\n",
        "oracle": {
            "limiter.py": "import math\n\nclass TokenBucket:\n    def __init__(self, rate, burst, now_fn):\n        self.rate = float(rate); self.burst = float(burst); self.tokens = float(burst); self.now = now_fn; self.last = float(now_fn())\n    def _refill(self):\n        cur = float(self.now())\n        if cur > self.last:\n            self.tokens = min(self.burst, self.tokens + (cur - self.last) * self.rate)\n            self.last = cur\n    def allow(self, cost=1.0):\n        self._refill()\n        if cost > self.burst or self.tokens + 1e-12 < cost:\n            return False\n        self.tokens = max(0.0, self.tokens - cost)\n        return True\n    def wait_time(self, cost=1.0):\n        self._refill()\n        if cost > self.burst:\n            return math.inf\n        if self.tokens + 1e-12 >= cost:\n            return 0.0\n        return (cost - self.tokens) / self.rate\n",
        },
    },
    {
        "id": "fc_csv_rfc",
        "files": {
            "csvp.py": "def parse_csv(text):\n    return [ln.split(',') for ln in text.splitlines()]\n",
        },
        "task": "Fix parse_csv(text) to handle RFC 4180 quoted fields containing commas, escaped double quotes ('\"\"'), embedded newlines inside quotes, and both CRLF and LF line endings without trailing blank rows.",
        "test": "from csvp import parse_csv\ns = 'a,\"b,c\",\"d\"\"e\"\\r\\n1,\"line1\\nline2\",3\\n'\nassert parse_csv(s) == [['a','b,c','d\"e'], ['1','line1\\nline2','3']]\nprint('OK')\n",
        "oracle": {
            "csvp.py": "import csv, io\n\ndef parse_csv(text):\n    return [row for row in csv.reader(io.StringIO(text, newline=''))]\n",
        },
    },
    {
        "id": "fc_sql_where",
        "files": {
            "where.py": "def filter_rows(rows, clause):\n    return rows\n",
        },
        "task": "Implement filter_rows(rows, clause) supporting comparisons (=, !=, <, <=, >, >=) on numbers/quoted strings, boolean AND/OR with AND binding tighter than OR, and IS NULL / IS NOT NULL.",
        "test": "from where import filter_rows\nrows = [{'a':1,'b':'x','c':None},{'a':5,'b':'y','c':2},{'a':10,'b':'x','c':3}]\nassert [r['a'] for r in filter_rows(rows, \"b = 'x' AND c IS NOT NULL OR a = 5\")] == [5,10]\nassert [r['a'] for r in filter_rows(rows, 'c IS NULL AND a < 2')] == [1]\nprint('OK')\n",
        "oracle": {
            "where.py": "import re\n\ndef _eval_atom(row, atom):\n    a = atom.strip()\n    m = re.fullmatch(r'(\\w+)\\s+IS\\s+(NOT\\s+)?NULL', a, re.I)\n    if m:\n        is_null = row.get(m.group(1)) is None\n        return (not is_null) if m.group(2) else is_null\n    m = re.fullmatch(r\"(\\w+)\\s*(=|!=|<=|>=|<|>)\\s*('([^']*)'|-?\\d+(?:\\.\\d+)?)\", a)\n    if not m:\n        raise ValueError(a)\n    col, op, raw, s_val = m.groups()\n    lhs = row.get(col)\n    if lhs is None:\n        return False\n    rhs = s_val if s_val is not None else float(raw)\n    if op == '=': return lhs == rhs\n    if op == '!=': return lhs != rhs\n    if op == '<': return lhs < rhs\n    if op == '<=': return lhs <= rhs\n    if op == '>': return lhs > rhs\n    return lhs >= rhs\n\ndef filter_rows(rows, clause):\n    or_parts = re.split(r'\\s+OR\\s+', clause, flags=re.I)\n    groups = [re.split(r'\\s+AND\\s+', p, flags=re.I) for p in or_parts]\n    return [r for r in rows if any(all(_eval_atom(r, a) for a in g) for g in groups)]\n",
        },
    },
    {
        "id": "fc_hunk_patch",
        "files": {
            "patcher.py": "def apply_hunk(lines, start_line, expected_old, new_lines):\n    return lines\n",
        },
        "task": "Implement apply_hunk(lines, start_line, expected_old, new_lines) using 1-indexed start_line. Validate that lines[start_line-1 : start_line-1+len(expected_old)] exactly matches expected_old (raising ValueError otherwise) and return a new list without mutating the input.",
        "test": "from patcher import apply_hunk\norig = ['a','b','c','d']\nout = apply_hunk(orig, 2, ['b','c'], ['B','C1','C2'])\nassert orig == ['a','b','c','d']\nassert out == ['a','B','C1','C2','d']\ntry:\n    apply_hunk(orig, 2, ['x'], ['y']); assert False\nexcept ValueError:\n    pass\nprint('OK')\n",
        "oracle": {
            "patcher.py": "def apply_hunk(lines, start_line, expected_old, new_lines):\n    i = start_line - 1\n    if i < 0 or list(lines[i:i+len(expected_old)]) != list(expected_old):\n        raise ValueError('Hunk context mismatch')\n    return list(lines[:i]) + list(new_lines) + list(lines[i+len(expected_old):])\n",
        },
    },
    {
        "id": "fc_cron_next",
        "files": {
            "cron.py": "def next_match(expr, dt):\n    return dt\n",
        },
        "task": "Implement next_match(expr, dt) for a 5-field cron expression (minute hour dom month dow; supporting '*', single int, comma lists, ranges 'a-b', and steps '*/n') returning the strictly next datetime strictly after dt (zeroing seconds/microseconds). Ignore dow/dom OR nuance by matching both.",
        "test": "from datetime import datetime\nfrom cron import next_match\nassert next_match('*/15 9-17 * * *', datetime(2026,1,1,9,15,30)) == datetime(2026,1,1,9,30,0)\nassert next_match('0 0 1 1 *', datetime(2026,1,1,0,0,0)) == datetime(2027,1,1,0,0,0)\nassert next_match('5,35 * * * *', datetime(2026,3,10,12,35,0)) == datetime(2026,3,10,13,5,0)\nprint('OK')\n",
        "oracle": {
            "cron.py": "from datetime import datetime, timedelta\n\ndef _parse(field, lo, hi):\n    vals = set()\n    for part in field.split(','):\n        if '/' in part:\n            base, step = part.split('/', 1); step = int(step)\n        else:\n            base, step = part, 1\n        if base == '*':\n            a, b = lo, hi\n        elif '-' in base:\n            a, b = map(int, base.split('-', 1))\n        else:\n            a = b = int(base)\n        vals.update(range(a, b + 1, step))\n    return vals\n\ndef next_match(expr, dt):\n    mf, hf, df, mof, dwf = expr.split()\n    mins, hrs, doms, mos = _parse(mf,0,59), _parse(hf,0,23), _parse(df,1,31), _parse(mof,1,12)\n    dws = _parse(dwf,0,6)\n    cur = dt.replace(second=0, microsecond=0) + timedelta(minutes=1)\n    limit = cur + timedelta(days=400)\n    while cur < limit:\n        if cur.month not in mos:\n            cur = (cur.replace(day=1, hour=0, minute=0) + timedelta(days=32)).replace(day=1); continue\n        if cur.day not in doms or ((cur.weekday()+1)%7) not in dws:\n            cur = (cur.replace(hour=0, minute=0) + timedelta(days=1)); continue\n        if cur.hour not in hrs:\n            cur = (cur.replace(minute=0) + timedelta(hours=1)); continue\n        if cur.minute in mins:\n            return cur\n        cur += timedelta(minutes=1)\n    raise ValueError('No match')\n",
        },
    },
]


def _grade_frontier_code(task: dict[str, Any], patches: dict[str, str]) -> bool:
    with tempfile.TemporaryDirectory(prefix="openllms-fc-") as td:
        ws = SafeWorkspace(Path(td))
        for fn, body in task["files"].items():
            ws.write_file(fn, body)
        for fn, body in patches.items():
            if not isinstance(body, str):
                return False
            ws.write_file(fn, body)
        res = ws.run_python(task["test"], timeout_s=8.0)
        return bool(res["ok"] and "OK" in res["stdout"])


def run_frontier_code_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["frontier_code_re"]
    tasks = FRONTIER_CODE_TASKS[: (meta["fast_n"] if fast else len(FRONTIER_CODE_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, task: dict[str, Any]) -> dict[str, Any]:
        files_txt = "\n\n".join(f"--- {fn} ---\n{body}" for fn, body in task["files"].items())
        prompt = (
            f"{task['task']}\n\nCurrent repository files:\n{files_txt}\n\n"
            "Return ONLY a JSON object mapping relative filename -> complete updated file contents."
        )
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=max(client.max_tokens, 2048))
            obj = extract_json_block(rep["content"])
            ok = isinstance(obj, dict) and _grade_frontier_code(task, obj)
            return {"id": task["id"], "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": task["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "frontier_code_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("frontier_code_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_frontier_code_re() -> tuple[bool, bool]:
    pos = all(_grade_frontier_code(t, t["oracle"]) for t in FRONTIER_CODE_TASKS)
    neg = any(_grade_frontier_code(t, {}) for t in FRONTIER_CODE_TASKS)
    return pos, (not neg)


# ==============================================================================
# 2. Terminal-Bench RE — 10 SafeWorkspace multi-turn engineering tasks
# ==============================================================================
def _setup_tb_tasks() -> list[dict[str, Any]]:
    def _t1_setup(ws: SafeWorkspace) -> None:
        ws.write_file("raw/sales.csv", "id,region,amount\n1,north,100.5\n2,NORTH,49.5\n3,south,200\n4,south,bad\n5,east,75\n")

    def _t1_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("out/totals.json", json.dumps({"north": 150.0, "south": 200.0, "east": 75.0}))

    def _t1_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("out/totals.json"))
            return numbers_match(d["north"], 150.0) and numbers_match(d["south"], 200.0) and numbers_match(d["east"], 75.0)
        except Exception:
            return False

    def _t2_setup(ws: SafeWorkspace) -> None:
        ws.write_file("logs/a.log", "2026-01-01 INFO ok\n2026-01-01 ERROR db_down\n")
        ws.write_file("logs/b.log", "2026-01-01 WARN slow\n2026-01-01 ERROR timeout\n2026-01-01 ERROR db_down\n")

    def _t2_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("out/errors.json", json.dumps({"total_errors": 3, "top_error": "db_down", "counts": {"db_down": 2, "timeout": 1}}))

    def _t2_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("out/errors.json"))
            return d.get("total_errors") == 3 and d.get("top_error") == "db_down" and d.get("counts", {}).get("db_down") == 2
        except Exception:
            return False

    def _t3_setup(ws: SafeWorkspace) -> None:
        ws.write_file("cfg/app.json", '{"host": "localhost", "port": 8080, "debug": true, "workers": 1}')

    def _t3_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("cfg/app.json", json.dumps({"host": "0.0.0.0", "port": 8080, "debug": False, "workers": 4}))

    def _t3_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("cfg/app.json"))
            return d.get("host") == "0.0.0.0" and d.get("port") == 8080 and d.get("debug") is False and d.get("workers") == 4
        except Exception:
            return False

    def _t4_setup(ws: SafeWorkspace) -> None:
        ws.write_file("dup/a.txt", "alpha-payload")
        ws.write_file("dup/sub/b.txt", "alpha-payload")
        ws.write_file("dup/c.txt", "beta-payload")

    def _t4_oracle(ws: SafeWorkspace) -> None:
        h = hashlib.sha256(b"alpha-payload").hexdigest()
        ws.write_file("out/dups.json", json.dumps({"duplicate_groups": 1, "sha256": h}))

    def _t4_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("out/dups.json"))
            return d.get("duplicate_groups") == 1 and d.get("sha256") == hashlib.sha256(b"alpha-payload").hexdigest()
        except Exception:
            return False

    def _t5_setup(ws: SafeWorkspace) -> None:
        db = ws.resolve("data/legacy.db")
        db.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(db))
        c.execute("CREATE TABLE users(id INT, full_name TEXT, active INT)")
        c.executemany("INSERT INTO users VALUES(?,?,?)", [(1, "Ada Lovelace", 1), (2, "Bob Smith", 0), (3, "Grace Hopper", 1)])
        c.commit(); c.close()

    def _t5_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("out/active_users.json", json.dumps(["Ada Lovelace", "Grace Hopper"]))

    def _t5_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("out/active_users.json"))
            return sorted(d) == ["Ada Lovelace", "Grace Hopper"]
        except Exception:
            return False

    def _t6_setup(ws: SafeWorkspace) -> None:
        ws.write_file("metrics/lat.txt", "\n".join(str(x) for x in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]))

    def _t6_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("out/stats.json", json.dumps({"mean": 55.0, "p50": 50.0, "p90": 90.0}))

    def _t6_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("out/stats.json"))
            return numbers_match(d["mean"], 55.0) and numbers_match(d["p90"], 90.0, abs_tol=10.0)
        except Exception:
            return False

    def _t7_setup(ws: SafeWorkspace) -> None:
        ws.write_file("pkg/math_util.py", "def add(a, b):\n    return a - b\n")

    def _t7_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("pkg/math_util.py", "def add(a, b):\n    return a + b\n")

    def _t7_check(ws: SafeWorkspace) -> bool:
        return bool(ws.run_python("from pkg.math_util import add\nassert add(3, 4) == 7 and add(-2, 5) == 3\n")["ok"])

    def _t8_setup(ws: SafeWorkspace) -> None:
        ws.write_file("data/leaves.txt", "a\nb\nc\nd\n")

    def _t8_oracle(ws: SafeWorkspace) -> None:
        hs = [hashlib.sha256(x.encode()).hexdigest() for x in ("a", "b", "c", "d")]
        p1 = hashlib.sha256((hs[0] + hs[1]).encode()).hexdigest()
        p2 = hashlib.sha256((hs[2] + hs[3]).encode()).hexdigest()
        root = hashlib.sha256((p1 + p2).encode()).hexdigest()
        ws.write_file("out/merkle.txt", root)

    def _t8_check(ws: SafeWorkspace) -> bool:
        try:
            hs = [hashlib.sha256(x.encode()).hexdigest() for x in ("a", "b", "c", "d")]
            p1 = hashlib.sha256((hs[0] + hs[1]).encode()).hexdigest()
            p2 = hashlib.sha256((hs[2] + hs[3]).encode()).hexdigest()
            root = hashlib.sha256((p1 + p2).encode()).hexdigest()
            return ws.read_file("out/merkle.txt").strip() == root
        except Exception:
            return False

    def _t9_setup(ws: SafeWorkspace) -> None:
        ws.write_file("deps/a.req", "foo==1.2.0\nbar==2.0.0\n")
        ws.write_file("deps/b.req", "foo==1.3.0\nbaz==0.5.0\n")

    def _t9_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("out/lock.json", json.dumps({"bar": "2.0.0", "baz": "0.5.0", "foo": "1.3.0"}))

    def _t9_check(ws: SafeWorkspace) -> bool:
        try:
            d = json.loads(ws.read_file("out/lock.json"))
            return d == {"bar": "2.0.0", "baz": "0.5.0", "foo": "1.3.0"}
        except Exception:
            return False

    def _t10_setup(ws: SafeWorkspace) -> None:
        ws.write_file("src/items.json", json.dumps([{"k": "x", "v": 10}, {"k": "y", "v": 30}, {"k": "x", "v": 25}]))

    def _t10_oracle(ws: SafeWorkspace) -> None:
        ws.write_file("out/by_key.json", json.dumps({"x": 35, "y": 30}))

    def _t10_check(ws: SafeWorkspace) -> bool:
        try:
            return json.loads(ws.read_file("out/by_key.json")) == {"x": 35, "y": 30}
        except Exception:
            return False

    return [
        {"id": "tb_csv_etl", "prompt": "Read raw/sales.csv, normalize regions to lowercase, skip non-numeric amounts, and write summed totals per region to out/totals.json.", "setup": _t1_setup, "oracle": _t1_oracle, "check": _t1_check},
        {"id": "tb_log_agg", "prompt": "Scan logs/*.log, count ERROR reasons (last token), and write out/errors.json with total_errors, top_error, and counts map.", "setup": _t2_setup, "oracle": _t2_oracle, "check": _t2_check},
        {"id": "tb_cfg_harden", "prompt": "Update cfg/app.json so host='0.0.0.0', debug=false, workers=4, keeping port=8080.", "setup": _t3_setup, "oracle": _t3_oracle, "check": _t3_check},
        {"id": "tb_dedup_hash", "prompt": "Inspect files under dup/, find duplicate content groups by SHA-256, and write out/dups.json with duplicate_groups and sha256 of the duplicated content.", "setup": _t4_setup, "oracle": _t4_oracle, "check": _t4_check},
        {"id": "tb_sqlite_export", "prompt": "Query data/legacy.db table users and write a JSON array of active (active=1) full_name values to out/active_users.json.", "setup": _t5_setup, "oracle": _t5_oracle, "check": _t5_check},
        {"id": "tb_lat_stats", "prompt": "Read metrics/lat.txt and write mean, p50, and p90 to out/stats.json.", "setup": _t6_setup, "oracle": _t6_oracle, "check": _t6_check},
        {"id": "tb_fix_pkg", "prompt": "Fix the bug in pkg/math_util.py so add(a, b) returns the sum.", "setup": _t7_setup, "oracle": _t7_oracle, "check": _t7_check},
        {"id": "tb_merkle", "prompt": "Compute SHA-256 Merkle root of the 4 non-empty lines in data/leaves.txt (hex digests concatenated as strings before hashing each parent pair) and write the root hex to out/merkle.txt.", "setup": _t8_setup, "oracle": _t8_oracle, "check": _t8_check},
        {"id": "tb_lockfile", "prompt": "Merge deps/a.req and deps/b.req keeping the highest version for any duplicate package and write sorted JSON object to out/lock.json.", "setup": _t9_setup, "oracle": _t9_oracle, "check": _t9_check},
        {"id": "tb_group_sum", "prompt": "Aggregate src/items.json by summing 'v' per 'k' and write JSON object to out/by_key.json.", "setup": _t10_setup, "oracle": _t10_oracle, "check": _t10_check},
    ]


TERMINAL_BENCH_TASKS = _setup_tb_tasks()


def run_terminal_bench_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["terminal_bench_re"]
    tasks = TERMINAL_BENCH_TASKS[: (meta["fast_n"] if fast else len(TERMINAL_BENCH_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, task: dict[str, Any]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="openllms-tb-") as td:
            ws = SafeWorkspace(Path(td))
            task["setup"](ws)
            try:
                res = client.run_tool_loop(
                    "You operate in a sandboxed workspace using list_files, read_file, write_file, and run_python.",
                    task["prompt"],
                    ws.openai_tools(),
                    ws.dispatch_tool,
                    max_turns=12,
                )
                ok = bool(task["check"](ws))
                return {"id": task["id"], "status": "pass" if ok else "wrong", "turns": res["turns"], "completion_tokens": res["completion_tokens"], "leaks": res["leaks"]}
            except Exception as exc:
                return {"id": task["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "terminal_bench_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("terminal_bench_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_terminal_bench_re() -> tuple[bool, bool]:
    pos_ok = True
    neg_ok = True
    for t in TERMINAL_BENCH_TASKS:
        with tempfile.TemporaryDirectory() as td:
            ws = SafeWorkspace(Path(td)); t["setup"](ws)
            if t["check"](ws):
                neg_ok = False
            t["oracle"](ws)
            if not t["check"](ws):
                pos_ok = False
    return pos_ok, neg_ok


# ==============================================================================
# 3. Terminal-Science RE — 10 pure-Python scientific computing problems
# ==============================================================================
SCIENCE_TASKS: list[dict[str, Any]] = [
    {"id": "sci_exp_decay_rk4", "prompt": "Solve dy/dt = -0.5*y, y(0)=10.0 on [0, 4] using pure Python. Print y(4) as a single float.", "target": 10.0 * math.exp(-2.0), "tol": 1e-2},
    {"id": "sci_kepler", "prompt": "Solve Kepler's equation E - 0.5*sin(E) = 1.0 for E in radians. Print E as a single float.", "target": 1.49870113351785, "tol": 1e-4},
    {"id": "sci_harmonic_ode", "prompt": "For x'' + x = 0 with x(0)=1, x'(0)=0, compute x(pi/3) + x'(pi/3). Print a single float.", "target": math.cos(math.pi / 3) - math.sin(math.pi / 3), "tol": 1e-3},
    {"id": "sci_ols_slope", "prompt": "Compute ordinary least-squares slope for points (1,2),(2,4.1),(3,5.9),(4,8.2). Print slope as a single float.", "target": 2.04, "tol": 1e-3},
    {"id": "sci_dft_peak", "prompt": "For x[n] = sin(2*pi*3*n/32) for n=0..31, compute the magnitude |X[3]| of the unnormalized DFT sum_{n=0}^{31} x[n]*exp(-2*pi*i*3*n/32). Print a single float.", "target": 16.0, "tol": 1e-2},
    {"id": "sci_heat_1d", "prompt": "For 1D heat equation u_t = u_xx on [0, pi] with u(x,0)=sin(x) and zero Dirichlet BCs, print u(pi/2, 1.0).", "target": math.exp(-1.0), "tol": 1e-3},
    {"id": "sci_chem_eq", "prompt": "For A <-> 2B with K = [B]^2/[A] = 4.0 and initial [A]=1.0, [B]=0.0, let x=[A]_reacted so (2x)^2/(1-x)=4. Print equilibrium [B]=2x.", "target": 2.0 * ((-4.0 + math.sqrt(16.0 + 16.0)) / 8.0), "tol": 1e-3},
    {"id": "sci_power_eig", "prompt": "Compute the largest eigenvalue of matrix [[4, 1], [2, 3]]. Print a single float.", "target": 5.0, "tol": 1e-4},
    {"id": "sci_gaussian_int", "prompt": "Compute integral from 0 to 1 of exp(-x^2) dx (error function erf(1)*sqrt(pi)/2). Print a single float.", "target": 0.746824132812427, "tol": 1e-3},
    {"id": "sci_sir_r0", "prompt": "In an SIR model with R0 = 2.5 and initial susceptible fraction s0=1.0, the final uninfected fraction s_inf satisfies s_inf = exp(-R0*(1 - s_inf)). Print final infected fraction (1 - s_inf).", "target": 0.89264495, "tol": 2e-3},
]


def _run_numeric_code_task(code: str, target: float, tol: float) -> bool:
    res = run_isolated_python(code, timeout_s=8.0)
    if not res["ok"]:
        return False
    lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
    return bool(lines) and numbers_match(lines[-1], target, rel_tol=tol, abs_tol=tol)


def run_terminal_science_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["terminal_science_re"]
    tasks = SCIENCE_TASKS[: (meta["fast_n"] if fast else len(SCIENCE_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        prompt = f"{t['prompt']}\nReturn ONLY a pure Python 3 stdlib script (no numpy/scipy needed) that prints the final answer."
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=max(client.max_tokens, 1024))
            ok = _run_numeric_code_task(extract_code_block(rep["content"], "python"), t["target"], t["tol"])
            return {"id": t["id"], "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "terminal_science_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("terminal_science_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_terminal_science_re() -> tuple[bool, bool]:
    pos = all(_run_numeric_code_task(f"print({t['target']!r})", t["target"], t["tol"]) for t in SCIENCE_TASKS)
    neg = any(_run_numeric_code_task(f"print({t['target'] + 10.0!r})", t["target"], t["tol"]) for t in SCIENCE_TASKS)
    return pos, (not neg)


# ==============================================================================
# 4. FrontierPhysics RE — 12 graduate/research physics problems
# ==============================================================================
PHYSICS_TASKS: list[dict[str, Any]] = [
    {"id": "phys_isco_schw", "prompt": "For a non-rotating Schwarzschild black hole, what is the ISCO radius in units of GM/c^2?", "target": 6.0, "tol": 1e-3},
    {"id": "phys_photon_sphere", "prompt": "Radius of the photon sphere around a Schwarzschild black hole in units of GM/c^2?", "target": 3.0, "tol": 1e-3},
    {"id": "phys_bell_entropy", "prompt": "Von Neumann entanglement entropy S = -Tr(rho_A log2 rho_A) in bits of one qubit in a maximally entangled Bell state?", "target": 1.0, "tol": 1e-3},
    {"id": "phys_carnot", "prompt": "Carnot efficiency of an engine operating between 1200 K and 300 K?", "target": 0.75, "tol": 1e-3},
    {"id": "phys_bcs_gap", "prompt": "Universal weak-coupling BCS ratio 2*Delta(0) / (k_B * T_c) (to 3 decimals)?", "target": 3.528, "tol": 1e-2},
    {"id": "phys_debye_cp", "prompt": "High-temperature Dulong-Petit molar heat capacity C_V/R of a 3D monatomic harmonic solid?", "target": 3.0, "tol": 1e-3},
    {"id": "phys_lorentz_gamma", "prompt": "Lorentz factor gamma for a particle traveling at v = 0.8c?", "target": 1.0 / 0.6, "tol": 1e-3},
    {"id": "phys_compton_max", "prompt": "For Compton scattering off an electron at theta = pi, delta_lambda / (h / (m_e c)) equals?", "target": 2.0, "tol": 1e-3},
    {"id": "phys_planck_x", "prompt": "Ratio of radiant energy density of a blackbody when temperature triples (T2 = 3*T1)?", "target": 81.0, "tol": 1e-3},
    {"id": "phys_sho_ground", "prompt": "Ground-state energy of a 3D isotropic quantum harmonic oscillator in units of hbar*omega?", "target": 1.5, "tol": 1e-3},
    {"id": "phys_bohr_n3", "prompt": "Ratio E_3 / E_1 of energy levels in a hydrogen atom?", "target": 1.0 / 9.0, "tol": 1e-3},
    {"id": "phys_ideal_adiabat", "prompt": "For a monatomic ideal gas (gamma=5/3) compressed adiabatically to half its volume, what is P_f / P_i?", "target": 2.0 ** (5.0 / 3.0), "tol": 1e-2},
]


def _extract_last_float(text: str) -> float | None:
    import re

    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", str(text or ""))
    return float(nums[-1]) if nums else None


def run_frontier_physics_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["frontier_physics_re"]
    tasks = PHYSICS_TASKS[: (meta["fast_n"] if fast else len(PHYSICS_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        prompt = f"{t['prompt']}\nReply with a single numeric value on the last line."
        try:
            rep = client.chat([{"role": "user", "content": prompt}], max_tokens=max(client.max_tokens, 512))
            val = _extract_last_float(rep["content"])
            ok = val is not None and numbers_match(val, t["target"], rel_tol=t["tol"], abs_tol=t["tol"])
            return {"id": t["id"], "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "frontier_physics_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("frontier_physics_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_frontier_physics_re() -> tuple[bool, bool]:
    pos = all(numbers_match(t["target"], t["target"], rel_tol=t["tol"], abs_tol=t["tol"]) for t in PHYSICS_TASKS)
    neg = any(numbers_match(t["target"] * 2.5 + 1.0, t["target"], rel_tol=t["tol"], abs_tol=t["tol"]) for t in PHYSICS_TASKS)
    return pos, (not neg)


# ==============================================================================
# 5. CritPt RE — 8 chained multi-checkpoint research problems
# ==============================================================================
CRITPT_TASKS: list[dict[str, Any]] = [
    {"id": "cp_damped_osc", "prompt": "Damped oscillator x'' + 2*x' + 5*x = 0. Return JSON keys: 'zeta' (damping ratio), 'omega_n', 'omega_d' (damped freq).", "expected": {"zeta": 1.0 / math.sqrt(5.0), "omega_n": math.sqrt(5.0), "omega_d": 2.0}},
    {"id": "cp_rc_circuit", "prompt": "Series RC circuit R=1000 Ohm, C=1e-6 F. Return JSON keys: 'tau_ms', 'fc_hz' (cutoff -3dB freq), 'gain_at_fc'.", "expected": {"tau_ms": 1.0, "fc_hz": 1000.0 / (2.0 * math.pi), "gain_at_fc": 1.0 / math.sqrt(2.0)}},
    {"id": "cp_binomial", "prompt": "X ~ Binomial(n=20, p=0.25). Return JSON keys: 'mean', 'var', 'std'.", "expected": {"mean": 5.0, "var": 3.75, "std": math.sqrt(3.75)}},
    {"id": "cp_projectile", "prompt": "Projectile launched at v0=20 m/s, angle=30 deg, g=10 m/s^2. Return JSON keys: 't_flight', 'h_max', 'range'.", "expected": {"t_flight": 2.0, "h_max": 5.0, "range": 20.0 * math.sqrt(3.0)}},
    {"id": "cp_matrix_2x2", "prompt": "Matrix A = [[3, 1], [1, 3]]. Return JSON keys: 'trace', 'det', 'eig_max'.", "expected": {"trace": 6.0, "det": 8.0, "eig_max": 4.0}},
    {"id": "cp_ideal_gas", "prompt": "2 moles ideal gas at T=300K, V=0.05 m^3, R=8.314. Return JSON keys: 'pv', 'p_kpa', 'internal_energy_j' (monatomic 3/2 nRT).", "expected": {"pv": 4988.4, "p_kpa": 99.768, "internal_energy_j": 7482.6}},
    {"id": "cp_bayes", "prompt": "Disease prev=0.01, sensitivity=0.99, false_pos=0.01. Return JSON keys: 'p_pos', 'ppv', 'npv'.", "expected": {"p_pos": 0.0198, "ppv": 0.5, "npv": 0.999898}},
    {"id": "cp_orbital", "prompt": "Circular orbit at radius r=2*R_earth where v_surf = 7.91 km/s. Return JSON keys: 'v_ratio' (v/v_surf), 't_ratio' (T/T_surf), 'g_ratio' (g/g_surf).", "expected": {"v_ratio": 1.0 / math.sqrt(2.0), "t_ratio": 2.0 * math.sqrt(2.0), "g_ratio": 0.25}},
]


def _grade_critpt(expected: dict[str, float], obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    return all(k in obj and numbers_match(obj[k], v, rel_tol=1e-2, abs_tol=1e-2) for k, v in expected.items())


def run_critpt_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["critpt_re"]
    tasks = CRITPT_TASKS[: (meta["fast_n"] if fast else len(CRITPT_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        try:
            rep = client.chat([{"role": "user", "content": t["prompt"] + "\nReturn ONLY valid JSON."}], max_tokens=max(client.max_tokens, 512))
            ok = _grade_critpt(t["expected"], extract_json_block(rep["content"]))
            return {"id": t["id"], "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "critpt_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("critpt_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_critpt_re() -> tuple[bool, bool]:
    pos = all(_grade_critpt(t["expected"], t["expected"]) for t in CRITPT_TASKS)
    neg = any(_grade_critpt(t["expected"], {k: 99999.0 for k in t["expected"]}) for t in CRITPT_TASKS)
    return pos, (not neg)


# ==============================================================================
# 6. TinkerBench RE — 6 Pareto-lift algorithmic optimization tasks
# ==============================================================================
TINKER_TASKS: list[dict[str, Any]] = [
    {
        "id": "tk_binpack",
        "prompt": "Write pack_bins(weights, cap) returning list of bins (each a list of weights <= cap) minimizing bin count. Must beat naive greedy next-fit on the hidden instance.",
        "harness": "ws=[70,60,50,50,40,30,30,20,20,10,10,10]; bins=pack_bins(ws, 100); assert sorted(x for b in bins for x in b)==sorted(ws) and all(sum(b)<=100 for b in bins) and len(bins)<=4; print('OK')",
        "oracle": "def pack_bins(weights, cap):\n    bins=[]\n    for w in sorted(weights, reverse=True):\n        placed=False\n        for b in bins:\n            if sum(b)+w<=cap:\n                b.append(w); placed=True; break\n        if not placed: bins.append([w])\n    return bins\n",
    },
    {
        "id": "tk_job_sched",
        "prompt": "Write max_profit_jobs(jobs) where jobs is list of (start, end, profit) non-overlapping intervals. Return max achievable profit int.",
        "harness": "js=[(1,3,50),(2,5,20),(4,6,70),(6,7,60),(5,8,30),(7,9,40)]; assert max_profit_jobs(js)==220; print('OK')",
        "oracle": "def max_profit_jobs(jobs):\n    import bisect\n    js=sorted(jobs, key=lambda x:x[1]); ends=[x[1] for x in js]; dp=[0]*(len(js)+1)\n    for i,(s,e,p) in enumerate(js,1):\n        j=bisect.bisect_right(ends, s, 0, i-1)\n        dp[i]=max(dp[i-1], dp[j]+p)\n    return dp[-1]\n",
    },
    {
        "id": "tk_tsp_small",
        "prompt": "Write tsp_tour(pts) returning a permutation of range(len(pts)) minimizing closed Euclidean tour length. Must achieve <= 4.15 on the unit square + center fixture.",
        "harness": "import math\npts=[(0,0),(1,0),(1,1),(0,1),(0.5,0.5)]\nt=tsp_tour(pts); assert sorted(t)==list(range(5))\nL=sum(math.dist(pts[t[i]], pts[t[(i+1)%5]]) for i in range(5))\nassert L<=4.45, L; print('OK')",
        "oracle": "def tsp_tour(pts):\n    import itertools, math\n    n=len(pts); best=None\n    for p in itertools.permutations(range(1,n)):\n        t=[0]+list(p); L=sum(math.dist(pts[t[i]], pts[t[(i+1)%n]]) for i in range(n))\n        if best is None or L<best[0]: best=(L,t)\n    return best[1]\n",
    },
    {
        "id": "tk_knapsack",
        "prompt": "Write knapsack(items, cap) where items=(weight, value) for 0/1 knapsack returning maximum total value.",
        "harness": "its=[(10,60),(20,100),(30,120),(15,75),(5,25)]; assert knapsack(its, 50)==260; print('OK')",
        "oracle": "def knapsack(items, cap):\n    dp=[0]*(cap+1)\n    for w,v in items:\n        for c in range(cap, w-1, -1):\n            dp[c]=max(dp[c], dp[c-w]+v)\n    return dp[cap]\n",
    },
    {
        "id": "tk_rle_compress",
        "prompt": "Write compress(s) and decompress(z) for lossless run-length encoding. Output length must be strictly less than 40% of 'A'*40+'B'*30+'C'*20+'D'*10.",
        "harness": "s='A'*40+'B'*30+'C'*20+'D'*10; z=compress(s); assert decompress(z)==s and len(z)<40; print('OK')",
        "oracle": "def compress(s):\n    if not s: return ''\n    out=[]; c=s[0]; k=1\n    for ch in s[1:]:\n        if ch==c: k+=1\n        else: out.append(f'{c}{k}'); c=ch; k=1\n    out.append(f'{c}{k}'); return ','.join(out)\ndef decompress(z):\n    if not z: return ''\n    return ''.join(p[0]*int(p[1:]) for p in z.split(','))\n",
    },
    {
        "id": "tk_lru_hitrate",
        "prompt": "Write belady_hits(seq, cap) returning optimal offline cache hit count for access sequence seq and capacity cap.",
        "harness": "seq=[1,2,3,4,1,2,5,1,2,3,4,5]; assert belady_hits(seq, 3)==5; print('OK')",
        "oracle": "def belady_hits(seq, cap):\n    cache=set(); hits=0\n    for i,x in enumerate(seq):\n        if x in cache: hits+=1; continue\n        if len(cache)>=cap:\n            fut={c:(seq[i+1:].index(c) if c in seq[i+1:] else 10**9) for c in cache}\n            cache.remove(max(fut, key=fut.get))\n        cache.add(x)\n    return hits\n",
    },
]


def _grade_tinker(task: dict[str, Any], code: str) -> bool:
    res = run_isolated_python(code + "\n\n" + task["harness"], timeout_s=8.0)
    return bool(res["ok"] and "OK" in res["stdout"])


def run_tinker_bench_re(client: OpenAICompatClient, *, fast: bool = False, concurrency: int = 1, on_progress=None, **_: Any) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["tinker_bench_re"]
    tasks = TINKER_TASKS[: (meta["fast_n"] if fast else len(TINKER_TASKS))]
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        try:
            rep = client.chat([{"role": "user", "content": t["prompt"] + "\nReturn ONLY complete Python code."}], max_tokens=max(client.max_tokens, 1024))
            ok = _grade_tinker(t, extract_code_block(rep["content"], "python"))
            return {"id": t["id"], "status": "pass" if ok else "wrong", "completion_tokens": rep["completion_tokens"], "leaks": rep["leaks"]}
        except Exception as exc:
            return {"id": t["id"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "tinker_bench_re", done, total, passed, errors, leaks)

    rows = run_parallel(tasks, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("tinker_bench_re", rows, time.perf_counter() - t0, meta=meta)


def self_check_tinker_bench_re() -> tuple[bool, bool]:
    pos = all(_grade_tinker(t, t["oracle"]) for t in TINKER_TASKS)
    neg = any(_grade_tinker(t, "pass") for t in TINKER_TASKS)
    return pos, (not neg)


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "frontier_code_re": run_frontier_code_re,
    "terminal_bench_re": run_terminal_bench_re,
    "terminal_science_re": run_terminal_science_re,
    "frontier_physics_re": run_frontier_physics_re,
    "critpt_re": run_critpt_re,
    "tinker_bench_re": run_tinker_bench_re,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "frontier_code_re": self_check_frontier_code_re,
    "terminal_bench_re": self_check_terminal_bench_re,
    "terminal_science_re": self_check_terminal_science_re,
    "frontier_physics_re": self_check_frontier_physics_re,
    "critpt_re": self_check_critpt_re,
    "tinker_bench_re": self_check_tinker_bench_re,
}
