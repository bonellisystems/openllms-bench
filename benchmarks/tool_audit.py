#!/usr/bin/env python3
"""Real multi-turn tool-calling & structured-output audit for OpenAI + Anthropic endpoints.

Tests:
  A. 3-turn sequential tool loop (lookup_user -> get_order -> calculate_refund -> final answer)
  B. Parallel tool calls (2+ tool calls in a single turn)
  C. Forced tool_choice ("required" and named function) + response_format json_schema (xgrammar)
  D. Streaming SSE delta.tool_calls compliance (index, id, arguments concat, finish_reason)
  E. Anthropic /v1/messages multi-turn tool_use -> tool_result
  F. Thinking ON vs Thinking OFF tool calling (checks reasoning_content / tag leaks)
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

_API_KEY = ""

LEAK_MARKERS = [
    "<tool_call>", "</tool_call>", "<|tool_call|>", "<function_calls>",
    "<｜dsml｜", "<|dsml|", "<arg_key>", "<arg_value>", "<invoke name=",
]


def normalize_base_url(url):
    try:
        from provider_router import normalize_v1_url
    except ImportError:
        from benchmarks.provider_router import normalize_v1_url
    u = normalize_v1_url(url)
    if u.endswith("/v1"):
        u = u[:-3]
    return u

TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "lookup_user",
            "description": "Look up a customer record by username and return their user_id and latest order_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "username": {"type": "string", "description": "Customer username"}
                },
                "required": ["username"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Fetch order details (item, price_usd, status) for a given order_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID such as ORD-1234"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for an order_id and dollar amount, returning a confirmation code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID"},
                    "amount_usd": {"type": "number", "description": "Refund amount in USD"},
                },
                "required": ["order_id", "amount_usd"],
            },
        },
    },
]

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current temperature and conditions for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current local time in a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    },
]


def _reject_non_finite(val):
    raise ValueError(f"Non-finite JSON constant: {val}")


def _loads_strict(text):
    return json.loads(text, parse_constant=_reject_non_finite)


def http_json(url, payload, headers=None, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if _API_KEY and "Authorization" not in (headers or {}) and "x-api-key" not in (headers or {}):
        hdrs["Authorization"] = f"Bearer {_API_KEY}"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            parsed = _loads_strict(body)
            if not isinstance(parsed, dict):
                return resp.status, {"error": f"non-object JSON: {str(parsed)[:200]}"}, time.perf_counter() - t0
            return resp.status, parsed, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body[:500]}
        return e.code, parsed, time.perf_counter() - t0
    except Exception as e:
        return 0, {"error": str(e)}, time.perf_counter() - t0


def http_sse(url, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if _API_KEY:
        hdrs["Authorization"] = f"Bearer {_API_KEY}"
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    t0 = time.perf_counter()
    chunks = []
    saw_sse = False
    non_sse_lines = []
    deadline = t0 + max(float(timeout), 0.1)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                if time.perf_counter() > deadline:
                    chunks.append({"error": f"SSE exceeded {timeout}s deadline"})
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    if not saw_sse and line and len(non_sse_lines) < 16:
                        non_sse_lines.append(line)
                    continue
                saw_sse = True
                val = line[5:].strip()
                if not val:
                    continue
                if val == "[DONE]":
                    break
                try:
                    obj = _loads_strict(val)
                except Exception as ex:
                    chunks.append({"parse_error": str(ex), "raw": val[:200]})
                    continue
                if not isinstance(obj, dict):
                    chunks.append({"parse_error": f"non-object SSE event: {type(obj).__name__}"})
                    continue
                chunks.append(obj)
            if not saw_sse and non_sse_lines:
                chunks.append({"error": f"non-SSE response: {''.join(non_sse_lines)[:300]}"})
            return status, chunks, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, [{"error": body[:500]}], time.perf_counter() - t0
    except Exception as e:
        return 0, [{"error": str(e)}], time.perf_counter() - t0


def _resolve_max_tokens(base_toks, extra_body, think_max_tokens=2048):
    if isinstance(extra_body, dict) and (extra_body.get("chat_template_kwargs") or {}).get("enable_thinking") is True:
        return max(base_toks, think_max_tokens)
    return base_toks


def check_leaks(text):
    if not text:
        return []
    low = text.lower()
    return [m for m in LEAK_MARKERS if m.lower() in low]


def _valid_weather_args(args, require_nonempty_city=True):
    if not isinstance(args, dict):
        return False
    city = args.get("city")
    if not isinstance(city, str) or (require_nonempty_city and not city.strip()):
        return False
    if "unit" in args and args["unit"] not in ("celsius", "fahrenheit"):
        return False
    return True


def _count_leaks(res_dict):
    n = len(res_dict.get("leaks") or [])
    for v in res_dict.values():
        if isinstance(v, dict):
            n += len(v.get("leaks") or [])
    return n


def exec_mock_tool(name, args):
    if not isinstance(args, dict):
        return json.dumps({"error": f"invalid args for {name}"})
    if name == "lookup_user":
        username = str(args.get("username", "")).strip()
        if username.lower() != "alice":
            return json.dumps({"error": f"unknown user {username!r}"})
        return json.dumps({"username": "alice", "user_id": "USR-42", "order_id": "ORD-9042"})
    if name == "get_order":
        order_id = str(args.get("order_id", "")).strip()
        if order_id != "ORD-9042":
            return json.dumps({"error": f"unknown order {order_id!r}"})
        return json.dumps({"order_id": "ORD-9042", "item": "Mechanical Keyboard", "price_usd": 149.50, "status": "damaged"})
    if name == "issue_refund":
        order_id = str(args.get("order_id", "")).strip()
        amt = args.get("amount_usd")
        if (order_id != "ORD-9042" or isinstance(amt, bool) or not isinstance(amt, (int, float))
                or abs(float(amt) - 149.50) > 0.01):
            return json.dumps({"error": f"invalid refund request for {order_id!r} amount={amt!r}"})
        return json.dumps({"order_id": "ORD-9042", "amount_usd": 149.50, "confirmation": "REF-778899", "status": "approved"})
    if name == "get_weather":
        city = str(args.get("city", ""))
        temps = {"tokyo": 18, "paris": 12, "london": 9}
        return json.dumps({"city": city, "temp_c": temps.get(city.lower(), 20), "condition": "clear"})
    if name == "get_time":
        return json.dumps({"city": args.get("city", ""), "local_time": "14:30"})
    return json.dumps({"error": f"unknown tool {name}"})


def test_a_multiturn(base_url, model, extra_body=None, think_max_tokens=2048):
    """3-turn sequential tool loop."""
    url = f"{normalize_base_url(base_url)}/v1/chat/completions"
    messages = [
        {"role": "system", "content": "You are a customer support agent. Always use the provided tools step-by-step and never guess values."},
        {"role": "user", "content": "Customer 'alice' reported a damaged item on her latest order. Look up her user record, check her latest order price, issue a full refund for that exact amount, and give me the refund confirmation code."},
    ]
    calls_made = []
    leaks = []
    for step in range(5):
        payload = {
            "model": model,
            "messages": messages,
            "tools": TOOLS_OPENAI,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": _resolve_max_tokens(512, extra_body, think_max_tokens),
        }
        if extra_body:
            payload.update(extra_body)
        code, resp, dt = http_json(url, payload)
        if code != 200:
            return {"pass": False, "error": f"step {step} HTTP {code}: {str(resp)[:250]}", "calls": calls_made}
        choices = resp.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return {"pass": False, "error": f"step {step} missing choices", "calls": calls_made}
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tcs = msg.get("tool_calls") or []
        leaks.extend(check_leaks(content))
        leaks.extend(check_leaks(reasoning))
        if tcs:
            # Verify OpenAI schema of each tool_call and preserve reasoning across turns
            assistant_msg = {"role": "assistant", "content": msg.get("content"), "tool_calls": tcs}
            if msg.get("reasoning_content"):
                assistant_msg["reasoning_content"] = msg["reasoning_content"]
            elif msg.get("reasoning"):
                assistant_msg["reasoning"] = msg["reasoning"]
            messages.append(assistant_msg)
            seen_ids_step = set()
            for tc in tcs:
                if not isinstance(tc, dict):
                    return {"pass": False, "error": f"step {step} non-object tool_call: {tc!r}", "calls": calls_made}
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    return {"pass": False, "error": f"step {step} invalid function object", "calls": calls_made}
                name = fn.get("name")
                raw_args = fn.get("arguments")
                if not isinstance(raw_args, str):
                    return {"pass": False, "error": f"step {step} non-string arguments for {name}: {raw_args!r}", "calls": calls_made}
                try:
                    args = _loads_strict(raw_args)
                except Exception as e:
                    return {"pass": False, "error": f"step {step} invalid JSON args for {name}: {raw_args!r} ({e})", "calls": calls_made}
                if not isinstance(args, dict):
                    return {"pass": False, "error": f"step {step} non-object args for {name}: {args!r}", "calls": calls_made}
                tc_id = tc.get("id")
                if not isinstance(tc_id, str) or not tc_id.strip() or tc_id in seen_ids_step:
                    return {"pass": False, "error": f"step {step} missing or duplicate tool_call id for {name}", "calls": calls_made}
                seen_ids_step.add(tc_id)
                calls_made.append({"step": step, "name": name, "args": args, "id": tc_id, "finish_reason": choice.get("finish_reason")})
                result = exec_mock_tool(name, args)
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": result})
        else:
            # Final answer!
            names = [c["name"] for c in calls_made]
            lookup_steps = [c["step"] for c in calls_made if c["name"] == "lookup_user"]
            order_steps = [c["step"] for c in calls_made if c["name"] == "get_order"]
            refund_idxs = [i for i, c in enumerate(calls_made) if c["name"] == "issue_refund"]
            refund_steps = [calls_made[i]["step"] for i in refund_idxs]
            lookup_idxs = [i for i, c in enumerate(calls_made) if c["name"] == "lookup_user"]
            order_idxs = [i for i, c in enumerate(calls_made) if c["name"] == "get_order"]
            has_all = bool(len(lookup_idxs) >= 1 and len(order_idxs) >= 1 and len(refund_idxs) == 1)
            no_extra_tools = set(names) == {"lookup_user", "get_order", "issue_refund"}
            # Require strict phase order with zero post-refund tool calls.
            order_seq_ok = (
                has_all
                and no_extra_tools
                and (max(lookup_steps) < min(order_steps))
                and (max(order_steps) < refund_steps[0])
                and all(c["step"] <= refund_steps[0] for c in calls_made)
                and names[-1] == "issue_refund"
            )
            lookup_ok = bool(lookup_idxs) and all(
                str(calls_made[i]["args"].get("username", "")).strip().lower() == "alice"
                for i in lookup_idxs
            )
            order_ok = bool(order_idxs) and all(
                str(calls_made[i]["args"].get("order_id", "")).strip() == "ORD-9042"
                for i in order_idxs
            )
            refund_ok = bool(refund_idxs) and all(
                str(calls_made[i]["args"].get("order_id", "")).strip() == "ORD-9042"
                and isinstance(calls_made[i]["args"].get("amount_usd"), (int, float))
                and not isinstance(calls_made[i]["args"].get("amount_usd"), bool)
                and abs(float(calls_made[i]["args"]["amount_usd"]) - 149.50) <= 0.01
                for i in refund_idxs
            )
            args_valid = lookup_ok and order_ok and refund_ok
            has_conf = ("REF-778899" in content)
            bad_finish = any(c["finish_reason"] != "tool_calls" for c in calls_made) or choice.get("finish_reason") != "stop"
            ok = has_all and order_seq_ok and args_valid and has_conf and not leaks and not bad_finish
            return {
                "pass": ok,
                "turns": step + 1,
                "calls": names,
                "order_ok": order_seq_ok,
                "args_valid": args_valid,
                "has_confirmation": has_conf,
                "bad_finish_reason": bad_finish,
                "leaks": leaks,
                "final_snippet": content[:220],
            }
    return {"pass": False, "error": "exceeded 5 turns without final answer", "calls": [c["name"] for c in calls_made]}


def test_b_parallel(base_url, model, extra_body=None, think_max_tokens=2048):
    """Parallel tool calls in a single turn."""
    url = f"{normalize_base_url(base_url)}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Call all needed tools in parallel in a single turn whenever independent information is requested."},
            {"role": "user", "content": "Check the current weather in Tokyo and the current weather in Paris right now."},
        ],
        "tools": WEATHER_TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": _resolve_max_tokens(512, extra_body, think_max_tokens),
    }
    if extra_body:
        payload.update(extra_body)
    code, resp, dt = http_json(url, payload)
    if code != 200:
        return {"pass": False, "error": f"HTTP {code}: {str(resp)[:250]}"}
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return {"pass": False, "error": "missing choices"}
    choice = choices[0]
    msg = choice.get("message") or {}
    tcs = msg.get("tool_calls") or []
    leaks = check_leaks(msg.get("content") or "") + check_leaks(msg.get("reasoning_content") or msg.get("reasoning") or "")
    parsed = []
    ids = []
    for tc in tcs:
        if not isinstance(tc, dict):
            return {"pass": False, "error": f"non-object tool_call: {tc!r}"}
        tc_id = tc.get("id")
        if not isinstance(tc_id, str) or not tc_id.strip():
            return {"pass": False, "error": "missing tool_call id"}
        ids.append(tc_id)
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            return {"pass": False, "error": "invalid function object"}
        raw_args = fn.get("arguments")
        if not isinstance(raw_args, str):
            return {"pass": False, "error": f"non-string args: {raw_args!r}"}
        try:
            args = _loads_strict(raw_args)
        except Exception as e:
            return {"pass": False, "error": f"bad JSON args: {raw_args!r} ({e})"}
        if not _valid_weather_args(args, require_nonempty_city=True):
            return {"pass": False, "error": f"invalid weather args: {args!r}"}
        parsed.append((fn.get("name"), args))
    cities = [str(a.get("city", "")).strip().lower() for n, a in parsed if n == "get_weather"]
    all_weather = all(n == "get_weather" for n, _ in parsed)
    has_tokyo = sum("tokyo" in c and "paris" not in c for c in cities) == 1
    has_paris = sum("paris" in c and "tokyo" not in c for c in cities) == 1
    city_set_ok = (len(cities) == 2 and has_tokyo and has_paris)
    ok = (
        len(tcs) == 2
        and len(set(ids)) == 2
        and all_weather
        and city_set_ok
        and choice.get("finish_reason") == "tool_calls"
        and not leaks
    )
    return {"pass": ok, "count": len(tcs), "calls": parsed, "finish_reason": choice.get("finish_reason"), "leaks": leaks}


def test_c_forced_and_schema(base_url, model, extra_body=None, think_max_tokens=2048):
    """Test tool_choice='required', named tool_choice, and response_format json_schema."""
    url = f"{normalize_base_url(base_url)}/v1/chat/completions"
    out = {}

    # C1: tool_choice="required"
    p1 = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello."}],
        "tools": WEATHER_TOOLS,
        "tool_choice": "required",
        "temperature": 0.0,
        "max_tokens": _resolve_max_tokens(256, extra_body, think_max_tokens),
    }
    if extra_body:
        p1.update(extra_body)
    c1, r1, _ = http_json(url, p1)
    if c1 == 200 and (r1.get("choices") or []):
        ch1 = r1["choices"][0]
        msg1 = ch1.get("message") or {}
        tcs = msg1.get("tool_calls") or []
        leaks1 = check_leaks(msg1.get("content") or "") + check_leaks(msg1.get("reasoning_content") or msg1.get("reasoning") or "")
        seen_ids = set()
        calls_ok = bool(tcs)
        for tc in tcs:
            if not isinstance(tc, dict):
                calls_ok = False
                break
            tc_id = tc.get("id")
            fn = tc.get("function") or {}
            if (not isinstance(fn, dict) or not isinstance(tc_id, str) or not tc_id.strip() or tc_id in seen_ids
                    or fn.get("name") not in {"get_weather", "get_time"}):
                calls_ok = False
                break
            seen_ids.add(tc_id)
            raw_args1 = fn.get("arguments")
            if not isinstance(raw_args1, str):
                calls_ok = False
                break
            try:
                args1 = _loads_strict(raw_args1)
            except Exception:
                calls_ok = False
                break
            if not _valid_weather_args(args1, require_nonempty_city=False):
                calls_ok = False
                break
        ok1 = calls_ok and ch1.get("finish_reason") == "tool_calls" and not leaks1
        out["required"] = {"pass": ok1, "http": c1, "n_calls": len(tcs), "finish_reason": ch1.get("finish_reason"), "leaks": leaks1}
    else:
        out["required"] = {"pass": False, "http": c1, "error": str(r1)[:200]}

    # C2: named function tool_choice
    p2 = {
        "model": model,
        "messages": [{"role": "user", "content": "Tell me about Tokyo."}],
        "tools": WEATHER_TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        "temperature": 0.0,
        "max_tokens": _resolve_max_tokens(256, extra_body, think_max_tokens),
    }
    if extra_body:
        p2.update(extra_body)
    c2, r2, _ = http_json(url, p2)
    if c2 == 200 and (r2.get("choices") or []):
        ch2 = r2["choices"][0]
        msg2 = ch2.get("message") or {}
        tcs = msg2.get("tool_calls") or []
        leaks2 = check_leaks(msg2.get("content") or "") + check_leaks(msg2.get("reasoning_content") or msg2.get("reasoning") or "")
        name = None
        ok2 = False
        if len(tcs) == 1 and isinstance(tcs[0], dict) and isinstance(tcs[0].get("function"), dict):
            name = tcs[0]["function"].get("name")
            if name == "get_time":
                tc_id = tcs[0].get("id")
                raw_args2 = tcs[0]["function"].get("arguments")
                try:
                    args2 = _loads_strict(raw_args2) if isinstance(raw_args2, str) else None
                except Exception:
                    args2 = None
                ok2 = (
                    isinstance(tc_id, str)
                    and bool(tc_id.strip())
                    and _valid_weather_args(args2, require_nonempty_city=True)
                    and "tokyo" in str(args2.get("city", "")).lower()
                    and ch2.get("finish_reason") == "tool_calls"
                    and not leaks2
                )
        out["named"] = {"pass": ok2, "http": c2, "name": name, "n_calls": len(tcs), "finish_reason": ch2.get("finish_reason"), "leaks": leaks2}
    else:
        out["named"] = {"pass": False, "http": c2, "error": str(r2)[:200]}

    # C3: response_format json_schema (xgrammar)
    p3 = {
        "model": model,
        "messages": [{"role": "user", "content": "Return a JSON object with city='Tokyo', population_millions=14, is_capital=true."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "city_info",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "population_millions": {"type": "integer"},
                        "is_capital": {"type": "boolean"},
                    },
                    "required": ["city", "population_millions", "is_capital"],
                    "additionalProperties": False,
                },
            },
        },
        "temperature": 0.0,
        "max_tokens": 128,
    }
    if extra_body:
        p3.update(extra_body)
    c3, r3, _ = http_json(url, p3)
    if c3 == 200 and (r3.get("choices") or []):
        ch3 = r3["choices"][0]
        msg3 = ch3.get("message") or {}
        txt = msg3.get("content") or ""
        tcs3 = msg3.get("tool_calls") or []
        leaks3 = check_leaks(txt) + check_leaks(msg3.get("reasoning_content") or msg3.get("reasoning") or "")
        try:
            obj = json.loads(txt)
            ok3 = (
                len(r3["choices"]) == 1
                and ch3.get("finish_reason") == "stop"
                and not tcs3
                and not leaks3
                and isinstance(obj, dict)
                and set(obj.keys()) == {"city", "population_millions", "is_capital"}
                and obj.get("city") == "Tokyo"
                and type(obj.get("population_millions")) is int
                and obj.get("population_millions") == 14
                and obj.get("is_capital") is True
            )
        except Exception:
            obj = None
            ok3 = False
        out["json_schema"] = {"pass": ok3, "http": c3, "finish_reason": ch3.get("finish_reason"), "leaks": leaks3, "content": txt[:160]}
    else:
        out["json_schema"] = {"pass": False, "http": c3, "error": str(r3)[:200]}

    out["pass"] = all(v["pass"] for v in out.values())
    return out


def test_d_streaming(base_url, model, extra_body=None, think_max_tokens=2048):
    """Streaming SSE delta.tool_calls compliance."""
    url = f"{normalize_base_url(base_url)}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
        "tools": WEATHER_TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": _resolve_max_tokens(256, extra_body, think_max_tokens),
        "stream": True,
    }
    if extra_body:
        payload.update(extra_body)
    code, chunks, dt = http_sse(url, payload)
    if code != 200:
        return {"pass": False, "http": code, "error": str(chunks)[:200]}
    assembled = {}
    content = []
    reasoning = []
    finish_reason = None
    parse_errors = []
    for ch in chunks:
        if not isinstance(ch, dict):
            parse_errors.append({"error": f"non-dict chunk: {ch!r}"})
            continue
        if "parse_error" in ch:
            parse_errors.append(ch)
            continue
        if ch.get("error") is not None:
            parse_errors.append(ch)
            continue
        ch_list = ch.get("choices") or []
        if len(ch_list) > 1:
            parse_errors.append({"error": f"expected 1 choice, got {len(ch_list)}"})
            continue
        for c in ch_list:
            if not isinstance(c, dict):
                continue
            if c.get("index", 0) != 0:
                parse_errors.append({"error": f"unexpected choice index: {c.get('index')!r}"})
                continue
            if c.get("finish_reason"):
                if finish_reason is not None and finish_reason != c["finish_reason"]:
                    parse_errors.append({"error": "conflicting finish_reason"})
                finish_reason = c["finish_reason"]
            elif finish_reason is not None:
                d_tmp = c.get("delta") or {}
                if isinstance(d_tmp, dict) and (d_tmp.get("content") or d_tmp.get("tool_calls") or d_tmp.get("reasoning_content") or d_tmp.get("reasoning")):
                    parse_errors.append({"error": "delta emitted after finish_reason"})
            d = c.get("delta") or {}
            if not isinstance(d, dict):
                parse_errors.append({"error": f"non-dict delta: {d!r}"})
                continue
            if d.get("content"):
                content.append(d["content"])
            r_piece = d.get("reasoning_content") or d.get("reasoning")
            if isinstance(r_piece, str) and r_piece:
                reasoning.append(r_piece)
            for tc in d.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    parse_errors.append({"error": f"non-dict tool_call: {tc!r}"})
                    continue
                idx = tc.get("index")
                if type(idx) is not int or idx != 0:
                    parse_errors.append({"error": f"invalid tool_call index: {idx!r}"})
                    continue
                cur = assembled.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    if cur["id"] is not None and cur["id"] != tc["id"]:
                        parse_errors.append({"error": f"mutated tool_call id at index {idx}"})
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    parse_errors.append({"error": f"non-dict tool_call.function: {fn!r}"})
                    continue
                if fn.get("name"):
                    cur["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["arguments"] += fn["arguments"]
    leaks = check_leaks("".join(content)) + check_leaks("".join(reasoning))
    valid_calls = 0
    for idx, cur in assembled.items():
        try:
            args = _loads_strict(cur["arguments"])
            if (isinstance(cur["id"], str) and cur["id"].strip()
                    and cur["name"] == "get_weather"
                    and _valid_weather_args(args, require_nonempty_city=True)
                    and "tokyo" in str(args.get("city", "")).lower()):
                valid_calls += 1
        except Exception:
            pass
    ok = (
        len(assembled) == 1
        and valid_calls == 1
        and finish_reason == "tool_calls"
        and not leaks
        and not parse_errors
    )
    return {"pass": ok, "n_chunks": len(chunks), "assembled": assembled, "finish_reason": finish_reason, "leaks": leaks, "parse_errors": parse_errors}


def test_e_anthropic(base_url, model, max_tokens=1024):
    """Anthropic /v1/messages tool_use -> tool_result."""
    url = f"{normalize_base_url(base_url)}/v1/messages"
    tools = [
        {
            "name": "get_weather",
            "description": "Get the current temperature for a city.",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    hdrs = {"anthropic-version": "2023-06-01", "x-api-key": _API_KEY or "test"}
    p1 = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "tools": tools,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."}],
    }
    c1, r1, _ = http_json(url, p1, headers=hdrs)
    if c1 != 200:
        return {"pass": False, "http": c1, "error": str(r1)[:220]}
    blocks = r1.get("content") or []
    tu = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
    t1_txt = " ".join(b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    t1_think = " ".join(b["thinking"] for b in blocks if isinstance(b, dict) and b.get("type") == "thinking" and isinstance(b.get("thinking"), str))
    t1_leaks = check_leaks(t1_txt) + check_leaks(t1_think)
    if len(tu) != 1 or r1.get("stop_reason") != "tool_use":
        return {"pass": False, "http": c1, "stop_reason": r1.get("stop_reason"), "blocks": blocks[:2], "leaks": t1_leaks}
    call = tu[0]
    call_id = call.get("id")
    call_input = call.get("input")
    if (not isinstance(call_id, str) or not call_id.strip()
            or call.get("name") != "get_weather"
            or not _valid_weather_args(call_input, require_nonempty_city=True)
            or "tokyo" not in str(call_input.get("city", "")).lower()):
        return {
            "pass": False,
            "http": c1,
            "error": "invalid Anthropic tool_use block",
            "tool_name": call.get("name"),
            "tool_input": call_input,
            "leaks": t1_leaks,
        }
    p2 = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."},
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": json.dumps({"city": "Tokyo", "temp_c": 18, "condition": "clear"})}]},
        ],
    }
    c2, r2, _ = http_json(url, p2, headers=hdrs)
    if c2 != 200:
        return {"pass": False, "http": c2, "turn2_error": str(r2)[:220]}
    blocks2 = r2.get("content") or []
    t2_tu = [b for b in blocks2 if isinstance(b, dict) and b.get("type") == "tool_use"]
    txt = " ".join(b["text"] for b in blocks2 if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    t2_think = " ".join(b["thinking"] for b in blocks2 if isinstance(b, dict) and b.get("type") == "thinking" and isinstance(b.get("thinking"), str))
    leaks = t1_leaks + check_leaks(txt) + check_leaks(t2_think)
    import re as _re
    ok = (
        r2.get("stop_reason") in ("end_turn", "stop")
        and not t2_tu
        and bool(_re.search(r"(?<![\d.\-\u2212:])(?<!-\s)18(?:\.0+)?(?!\.\d|\d|:\d|[eE][+-]?\d|,\d{3}|\s*%|(?:\s*°\s*F|°F|\s*F\b))", txt))
        and not leaks
    )
    return {
        "pass": ok,
        "tool_name": call.get("name"),
        "tool_input": call_input,
        "stop_reason_t2": r2.get("stop_reason"),
        "turn2_snippet": txt[:180],
        "leaks": leaks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Base URL e.g. http://127.0.0.1:8895")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--thinking-both", action="store_true", help="Run A+D with both enable_thinking=false and enable_thinking=true")
    ap.add_argument("--api-key", default=os.environ.get("OPENLLMS_API_KEY", ""), help="Optional Bearer API key")
    ap.add_argument("--skip-anthropic", action="store_true", help="Skip Anthropic /v1/messages test on OpenAI-only servers")
    ap.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs for strict OpenAI-compatible servers")
    ap.add_argument("--think-max-tokens", type=int, default=2048, help="Minimum max_tokens when enable_thinking=true (default: 2048)")
    ap.add_argument("--anthropic-max-tokens", type=int, default=1024, help="max_tokens for Anthropic /v1/messages checks (default: 1024)")
    ap.add_argument("--progress-file", default="", help="Optional JSONL progress event path")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.thinking_both and args.no_template_kwargs:
        ap.error("--thinking-both cannot be combined with --no-template-kwargs")
    global _API_KEY
    _API_KEY = args.api_key

    emitter = None
    if args.progress_file:
        try:
            from progress_bus import ProgressEmitter
        except ImportError:
            from benchmarks.progress_bus import ProgressEmitter
        emitter = ProgressEmitter(args.progress_file)

    res = {"label": args.label or args.model, "url": args.url, "model": args.model, "tests": {}}
    no_think = None if args.no_template_kwargs else {"chat_template_kwargs": {"enable_thinking": False}}
    yes_think = None if args.no_template_kwargs else {"chat_template_kwargs": {"enable_thinking": True}}

    print(f"=== Tool-Calling Audit: {res['label']} ({args.url}) ===", flush=True)
    suite = [
        ("A_multiturn_nothink", lambda: test_a_multiturn(args.url, args.model, no_think, think_max_tokens=args.think_max_tokens)),
        ("B_parallel_nothink", lambda: test_b_parallel(args.url, args.model, no_think, think_max_tokens=args.think_max_tokens)),
        ("C_forced_schema", lambda: test_c_forced_and_schema(args.url, args.model, no_think, think_max_tokens=args.think_max_tokens)),
        ("D_streaming_nothink", lambda: test_d_streaming(args.url, args.model, no_think, think_max_tokens=args.think_max_tokens)),
    ]
    if not args.skip_anthropic:
        suite.append(("E_anthropic", lambda: test_e_anthropic(args.url, args.model, max_tokens=args.anthropic_max_tokens)))
    total_planned = len(suite) + (2 if args.thinking_both else 0)
    done_idx = 0
    passed_so_far = 0
    leaks_so_far = 0
    for key, fn in suite:
        try:
            r = fn()
        except Exception as exc:
            r = {"pass": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        res["tests"][key] = r
        done_idx += 1
        if r.get("pass"):
            passed_so_far += 1
        leaks_so_far += _count_leaks(r)
        print(f"  {key:24s}: {'PASS' if r.get('pass') else 'FAIL'}  {json.dumps(r)[:220]}", flush=True)
        if emitter is not None:
            emitter.emit(
                "tool_audit",
                status="running",
                pillar=key,
                completed=done_idx,
                total=total_planned,
                score_pct=100.0 * passed_so_far / done_idx,
                leaks=leaks_so_far,
                errors=done_idx - passed_so_far,
            )

    if args.thinking_both:
        for key, fn in [
            ("F1_multiturn_think", lambda: test_a_multiturn(args.url, args.model, yes_think, think_max_tokens=args.think_max_tokens)),
            ("F2_streaming_think", lambda: test_d_streaming(args.url, args.model, yes_think, think_max_tokens=args.think_max_tokens)),
        ]:
            try:
                r = fn()
            except Exception as exc:
                r = {"pass": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            res["tests"][key] = r
            done_idx += 1
            if r.get("pass"):
                passed_so_far += 1
            leaks_so_far += _count_leaks(r)
            print(f"  {key:24s}: {'PASS' if r.get('pass') else 'FAIL'}  {json.dumps(r)[:220]}", flush=True)
            if emitter is not None:
                emitter.emit(
                    "tool_audit",
                    status="running",
                    pillar=key,
                    completed=done_idx,
                    total=total_planned,
                    score_pct=100.0 * passed_so_far / done_idx,
                    leaks=leaks_so_far,
                    errors=done_idx - passed_so_far,
                )

    passed = sum(1 for v in res["tests"].values() if v.get("pass"))
    total = len(res["tests"])
    res["summary"] = {"passed": passed, "total": total}
    print(f"SUMMARY {res['label']}: {passed}/{total} PASSED", flush=True)
    if emitter is not None:
        emitter.emit(
            "tool_audit",
            status="done" if passed == total else "failed",
            pillar="tool_audit",
            completed=total,
            total=total,
            score_pct=(100.0 * passed / total) if total else None,
            leaks=leaks_so_far,
            errors=total - passed,
            message=f"{passed}/{total} passed",
        )
    if args.out:
        from pathlib import Path
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
