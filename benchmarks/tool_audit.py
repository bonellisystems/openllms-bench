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
    "<｜DSML｜", "<arg_key>", "<arg_value>",
]


def normalize_base_url(url):
    u = (url or "").strip().rstrip("/")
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
                    "order_id": {"type": "string", "description": "Order ID such as ORD-9042"}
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
            return resp.status, json.loads(body), time.perf_counter() - t0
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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                val = line[5:].strip()
                if val == "[DONE]":
                    break
                try:
                    chunks.append(json.loads(val))
                except Exception as ex:
                    chunks.append({"parse_error": str(ex), "raw": val[:200]})
            return status, chunks, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, [{"error": body[:500]}], time.perf_counter() - t0
    except Exception as e:
        return 0, [{"error": str(e)}], time.perf_counter() - t0


def check_leaks(text):
    if not text:
        return []
    return [m for m in LEAK_MARKERS if m in text]


def exec_mock_tool(name, args):
    if name == "lookup_user":
        return json.dumps({"username": args.get("username", "alice"), "user_id": "USR-42", "order_id": "ORD-9042"})
    if name == "get_order":
        return json.dumps({"order_id": args.get("order_id", "ORD-9042"), "item": "Mechanical Keyboard", "price_usd": 149.50, "status": "damaged"})
    if name == "issue_refund":
        return json.dumps({"order_id": args.get("order_id"), "amount_usd": args.get("amount_usd"), "confirmation": "REF-778899", "status": "approved"})
    if name == "get_weather":
        city = str(args.get("city", ""))
        temps = {"tokyo": 18, "paris": 12, "london": 9}
        return json.dumps({"city": city, "temp_c": temps.get(city.lower(), 20), "condition": "clear"})
    if name == "get_time":
        return json.dumps({"city": args.get("city", ""), "local_time": "14:30"})
    return json.dumps({"error": f"unknown tool {name}"})


def test_a_multiturn(base_url, model, extra_body=None):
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
            "max_tokens": 512,
        }
        if extra_body:
            payload.update(extra_body)
        code, resp, dt = http_json(url, payload)
        if code != 200:
            return {"pass": False, "error": f"step {step} HTTP {code}: {str(resp)[:250]}", "calls": calls_made}
        choice = resp["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        leaks.extend(check_leaks(content))
        if tcs:
            # Verify OpenAI schema of each tool_call and preserve reasoning_content across turns
            assistant_msg = {"role": "assistant", "content": msg.get("content"), "tool_calls": tcs}
            if msg.get("reasoning_content"):
                assistant_msg["reasoning_content"] = msg["reasoning_content"]
            messages.append(assistant_msg)
            for tc in tcs:
                fn = tc.get("function", {})
                name = fn.get("name")
                raw_args = fn.get("arguments", "")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception as e:
                    return {"pass": False, "error": f"step {step} invalid JSON args for {name}: {raw_args!r} ({e})", "calls": calls_made}
                tc_id = tc.get("id")
                if not tc_id:
                    return {"pass": False, "error": f"step {step} missing tool_call id for {name}", "calls": calls_made}
                calls_made.append({"step": step, "name": name, "args": args, "id": tc_id, "finish_reason": choice.get("finish_reason")})
                result = exec_mock_tool(name, args)
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": result})
        else:
            # Final answer!
            names = [c["name"] for c in calls_made]
            has_all = ("lookup_user" in names and "get_order" in names and "issue_refund" in names)
            lookup_ok = any(
                c["name"] == "lookup_user"
                and isinstance(c["args"], dict)
                and "alice" in str(c["args"].get("username", "")).lower()
                for c in calls_made
            )
            order_ok = any(
                c["name"] == "get_order"
                and isinstance(c["args"], dict)
                and str(c["args"].get("order_id", "")).strip() == "ORD-9042"
                for c in calls_made
            )
            refund_ok = any(
                c["name"] == "issue_refund"
                and isinstance(c["args"], dict)
                and str(c["args"].get("order_id", "")).strip() == "ORD-9042"
                and isinstance(c["args"].get("amount_usd"), (int, float))
                and not isinstance(c["args"].get("amount_usd"), bool)
                and abs(float(c["args"]["amount_usd"]) - 149.50) <= 0.01
                for c in calls_made
            )
            args_valid = lookup_ok and order_ok and refund_ok
            has_conf = ("REF-778899" in content)
            bad_finish = any(c["finish_reason"] != "tool_calls" for c in calls_made)
            ok = has_all and args_valid and has_conf and not leaks and not bad_finish
            return {
                "pass": ok,
                "turns": step + 1,
                "calls": names,
                "args_valid": args_valid,
                "has_confirmation": has_conf,
                "bad_finish_reason": bad_finish,
                "leaks": leaks,
                "final_snippet": content[:220],
            }
    return {"pass": False, "error": "exceeded 5 turns without final answer", "calls": [c["name"] for c in calls_made]}


def test_b_parallel(base_url, model, extra_body=None):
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
        "max_tokens": 512,
    }
    if extra_body:
        payload.update(extra_body)
    code, resp, dt = http_json(url, payload)
    if code != 200:
        return {"pass": False, "error": f"HTTP {code}: {str(resp)[:250]}"}
    choice = resp["choices"][0]
    msg = choice["message"]
    tcs = msg.get("tool_calls") or []
    leaks = check_leaks(msg.get("content") or "")
    parsed = []
    for tc in tcs:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments", "{}"))
        except Exception as e:
            return {"pass": False, "error": f"bad JSON args: {fn.get('arguments')!r} ({e})"}
        parsed.append((fn.get("name"), args))
    cities = [str(a.get("city", "")).lower() for n, a in parsed if n == "get_weather"]
    ok = (len(tcs) >= 2 and "tokyo" in " ".join(cities) and "paris" in " ".join(cities) and choice.get("finish_reason") == "tool_calls" and not leaks)
    return {"pass": ok, "count": len(tcs), "calls": parsed, "finish_reason": choice.get("finish_reason"), "leaks": leaks}


def test_c_forced_and_schema(base_url, model, extra_body=None):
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
        "max_tokens": 256,
    }
    if extra_body:
        p1.update(extra_body)
    c1, r1, _ = http_json(url, p1)
    if c1 == 200:
        tcs = r1["choices"][0]["message"].get("tool_calls") or []
        valid_json = False
        if tcs:
            try:
                json.loads(tcs[0]["function"]["arguments"])
                valid_json = True
            except Exception:
                pass
        out["required"] = {"pass": bool(tcs and valid_json), "http": c1, "n_calls": len(tcs), "finish_reason": r1["choices"][0].get("finish_reason")}
    else:
        out["required"] = {"pass": False, "http": c1, "error": str(r1)[:200]}

    # C2: named function tool_choice
    p2 = {
        "model": model,
        "messages": [{"role": "user", "content": "Tell me about Tokyo."}],
        "tools": WEATHER_TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        "temperature": 0.0,
        "max_tokens": 256,
    }
    if extra_body:
        p2.update(extra_body)
    c2, r2, _ = http_json(url, p2)
    if c2 == 200:
        tcs = r2["choices"][0]["message"].get("tool_calls") or []
        name = tcs[0]["function"]["name"] if tcs else None
        valid_json = False
        if tcs:
            try:
                json.loads(tcs[0]["function"]["arguments"])
                valid_json = True
            except Exception:
                pass
        out["named"] = {"pass": (name == "get_time" and valid_json), "http": c2, "name": name}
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
    if c3 == 200:
        txt = r3["choices"][0]["message"].get("content") or ""
        try:
            obj = json.loads(txt)
            ok3 = (
                isinstance(obj, dict)
                and set(obj.keys()) == {"city", "population_millions", "is_capital"}
                and obj.get("city") == "Tokyo"
                and type(obj.get("population_millions")) is int
                and obj.get("population_millions") == 14
                and obj.get("is_capital") is True
            )
        except Exception:
            obj = None
            ok3 = False
        out["json_schema"] = {"pass": ok3, "http": c3, "content": txt[:160]}
    else:
        out["json_schema"] = {"pass": False, "http": c3, "error": str(r3)[:200]}

    out["pass"] = all(v["pass"] for v in out.values())
    return out


def test_d_streaming(base_url, model, extra_body=None):
    """Streaming SSE delta.tool_calls compliance."""
    url = f"{normalize_base_url(base_url)}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
        "tools": WEATHER_TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": True,
    }
    if extra_body:
        payload.update(extra_body)
    code, chunks, dt = http_sse(url, payload)
    if code != 200:
        return {"pass": False, "http": code, "error": str(chunks)[:200]}
    assembled = {}
    content = []
    finish_reason = None
    parse_errors = []
    for ch in chunks:
        if "parse_error" in ch:
            parse_errors.append(ch)
            continue
        for c in ch.get("choices", []):
            if c.get("finish_reason"):
                finish_reason = c["finish_reason"]
            d = c.get("delta", {})
            if d.get("content"):
                content.append(d["content"])
            for tc in d.get("tool_calls") or []:
                idx = tc.get("index", 0)
                cur = assembled.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["arguments"] += fn["arguments"]
    leaks = check_leaks("".join(content))
    valid_calls = 0
    for idx, cur in assembled.items():
        try:
            args = json.loads(cur["arguments"])
            if cur["id"] and cur["name"] == "get_weather" and "tokyo" in str(args.get("city", "")).lower():
                valid_calls += 1
        except Exception:
            pass
    ok = (valid_calls >= 1 and finish_reason == "tool_calls" and not leaks and not parse_errors)
    return {"pass": ok, "n_chunks": len(chunks), "assembled": assembled, "finish_reason": finish_reason, "leaks": leaks}


def test_e_anthropic(base_url, model):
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
        "max_tokens": 256,
        "temperature": 0.0,
        "tools": tools,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."}],
    }
    c1, r1, _ = http_json(url, p1, headers=hdrs)
    if c1 != 200:
        return {"pass": False, "http": c1, "error": str(r1)[:220]}
    blocks = r1.get("content") or []
    tu = [b for b in blocks if b.get("type") == "tool_use"]
    if not tu or r1.get("stop_reason") != "tool_use":
        return {"pass": False, "http": c1, "stop_reason": r1.get("stop_reason"), "blocks": blocks[:2]}
    call = tu[0]
    p2 = {
        "model": model,
        "max_tokens": 256,
        "temperature": 0.0,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."},
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": json.dumps({"city": "Tokyo", "temp_c": 18, "condition": "clear"})}]},
        ],
    }
    c2, r2, _ = http_json(url, p2, headers=hdrs)
    if c2 != 200:
        return {"pass": False, "http": c2, "turn2_error": str(r2)[:220]}
    txt = " ".join(b.get("text", "") for b in (r2.get("content") or []) if b.get("type") == "text")
    leaks = check_leaks(txt)
    ok = ("18" in txt and not leaks)
    return {"pass": ok, "tool_name": call.get("name"), "tool_input": call.get("input"), "turn2_snippet": txt[:180], "leaks": leaks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Base URL e.g. http://127.0.0.1:8895")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--thinking-both", action="store_true", help="Run A+D with both enable_thinking=false and enable_thinking=true")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Optional Bearer API key")
    ap.add_argument("--skip-anthropic", action="store_true", help="Skip Anthropic /v1/messages test on OpenAI-only servers")
    ap.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs for strict OpenAI-compatible servers")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    global _API_KEY
    _API_KEY = args.api_key

    res = {"label": args.label or args.model, "url": args.url, "model": args.model, "tests": {}}
    no_think = None if args.no_template_kwargs else {"chat_template_kwargs": {"enable_thinking": False}}
    yes_think = None if args.no_template_kwargs else {"chat_template_kwargs": {"enable_thinking": True}}

    print(f"=== Tool-Calling Audit: {res['label']} ({args.url}) ===", flush=True)
    suite = [
        ("A_multiturn_nothink", lambda: test_a_multiturn(args.url, args.model, no_think)),
        ("B_parallel_nothink", lambda: test_b_parallel(args.url, args.model, no_think)),
        ("C_forced_schema", lambda: test_c_forced_and_schema(args.url, args.model, no_think)),
        ("D_streaming_nothink", lambda: test_d_streaming(args.url, args.model, no_think)),
    ]
    if not args.skip_anthropic:
        suite.append(("E_anthropic", lambda: test_e_anthropic(args.url, args.model)))
    for key, fn in suite:
        r = fn()
        res["tests"][key] = r
        print(f"  {key:24s}: {'PASS' if r.get('pass') else 'FAIL'}  {json.dumps(r)[:220]}", flush=True)

    if args.thinking_both:
        for key, fn in [
            ("F1_multiturn_think", lambda: test_a_multiturn(args.url, args.model, yes_think)),
            ("F2_streaming_think", lambda: test_d_streaming(args.url, args.model, yes_think)),
        ]:
            r = fn()
            res["tests"][key] = r
            print(f"  {key:24s}: {'PASS' if r.get('pass') else 'FAIL'}  {json.dumps(r)[:220]}", flush=True)

    passed = sum(1 for v in res["tests"].values() if v.get("pass"))
    total = len(res["tests"])
    res["summary"] = {"passed": passed, "total": total}
    print(f"SUMMARY {res['label']}: {passed}/{total} PASSED", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
