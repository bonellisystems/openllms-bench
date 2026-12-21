"""EnterpriseOps-Gym oracle tools. Synthetic services only, no external accounts."""
from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
import zipfile
from contextlib import contextmanager

import httpx

from mac_panels import asset
from quant_compare import check_model, usage_counts

# Official project images currently ship amd64. Use Docker emulation on Apple Silicon.
IMAGES = {
    "gym-calendar": ("calendar", 8003, "994c5421a6dd065861bc7f813a177f6d408875e9df60fe8d012959bc4510da02"),
    "gym-email-mcp": ("email", 8005, "69c2081fe4ab0962b86233f9fb52b307b8ad0019f6746ba64ce75851036201cd"),
    "gym-google-drive-mcp": ("drive", 8005, "3475962fcf6da7675e194dbf138de01fa3e96134a302ad47316e4111a5e63f32"),
    "sn-csm-server": ("csm", 8005, "eaa456ac9aa85728426e7d3813a0bbca0949d6a8695be30e26f03894e6e6b189"),
}
MAX_TURNS = 24


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=300).strip()


@contextmanager
def gyms():
    ids, urls = [], {}
    try:
        for name, (domain, port, sha) in IMAGES.items():
            image = f"shivakrishnareddyma225/enterpriseops-gym-mcp-{domain}@sha256:{sha}"
            cname = f"openllms-gym-{domain}-{uuid.uuid4().hex[:12]}"
            ids.append(cname)
            cid = docker("run", "-d", "--rm", "--name", cname, "--platform", "linux/amd64",
                         "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=256",
                         "-p", f"127.0.0.1::{port}", image)
            urls[name] = "http://" + docker("port", cid, str(port)).splitlines()[0]
        with httpx.Client(trust_env=False, timeout=2) as client:
            for name, url in urls.items():
                for _ in range(90):
                    try:
                        client.get(url)
                        break
                    except httpx.HTTPError:
                        time.sleep(1)
                else:
                    raise RuntimeError(f"{name} failed to start")
        yield urls
    finally:
        for cid in ids:
            subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, check=False)


class Service:
    def __init__(self, client, url, config, archive):
        self.client, self.url = client, url
        self.db = "bench_" + uuid.uuid4().hex
        seed = archive.read(config["seed_database_file"]).decode()
        client.post(url + "/api/seed-database", json={
            "database_id": self.db, "name": self.db, "description": "Isolated benchmark",
            "sql_content": seed,
        }, timeout=180).raise_for_status()
        self.headers = {"Accept": "application/json, text/event-stream", "x-database-id": self.db}
        for key, value in (config.get("context") or {}).items():
            name = key.lower() if key.lower().startswith("x-") else "x-" + key.lower().replace("_", "-")
            self.headers[name] = str(value)
        self.seq = 0
        self.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                "clientInfo": {"name": "openllms", "version": "1"}})
        self.rpc("notifications/initialized", {}, notify=True)

    def _parse_rpc(self, r, expected_id):
        content_type = r.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            data = None
            for line in r.text.splitlines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    continue
                if "result" in obj or "error" in obj:
                    if obj.get("id") == expected_id:
                        data = obj
                        break
                    if data is None and obj.get("id") is None:
                        data = obj
            if data is None:
                raise ValueError("Missing JSON-RPC response in SSE stream")
            return data
        return r.json()

    def rpc(self, method, params, notify=False, timeout=None, _retried=False):
        self.seq += 1
        req_id = self.seq
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            payload["id"] = req_id
        kwargs = {"json": payload, "headers": self.headers}
        if timeout is not None:
            kwargs["timeout"] = timeout
        r = self.client.post(self.url + "/mcp", **kwargs)
        if r.status_code == 404 and not _retried and method != "initialize" and "mcp-session-id" in self.headers:
            self.headers.pop("mcp-session-id", None)
            self.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                    "clientInfo": {"name": "openllms", "version": "1"}}, _retried=True)
            self.rpc("notifications/initialized", {}, notify=True, _retried=True)
            return self.rpc(method, params, notify=notify, timeout=timeout, _retried=True)
        r = r.raise_for_status()
        if "mcp-session-id" in r.headers:
            self.headers["mcp-session-id"] = r.headers["mcp-session-id"]
        if notify:
            return
        data = self._parse_rpc(r, req_id)
        if not isinstance(data, dict):
            raise ValueError("Invalid JSON-RPC envelope")
        if data.get("error") is not None:
            if method == "tools/call":
                return {"isError": True, "content": data["error"]}
            raise RuntimeError(f"MCP error in {method}: {data['error']}")
        if "result" not in data:
            raise ValueError(f"Missing result in MCP response for {method}")
        return data["result"]

    def check(self, rule):
        response = self.client.post(self.url + "/api/sql-runner", headers=self.headers,
                                    json={"query": rule["query"], "database_id": self.db})
        result = response.raise_for_status().json()
        if result.get("error") or result.get("success") is False:
            return False
        rows = result.get("data")
        if rows is None:
            rows = result.get("rows")
        if (not isinstance(rows, list) or len(rows) != 1
                or not isinstance(rows[0], (dict, list)) or len(rows[0]) != 1):
            raise ValueError("Unrecognized SQL verifier result")
        actual = next(iter(rows[0].values())) if isinstance(rows[0], dict) else rows[0][0]
        if type(actual) is not int or actual < 0:
            raise ValueError("Expected one nonnegative integer from the SQL verifier")
        expected = rule["expected_value"]
        if isinstance(expected, bool) or not isinstance(expected, (int, float)):
            raise ValueError("Invalid expected_value in SQL verifier")
        if rule["comparison_type"] == "equals":
            return actual == expected
        if rule["comparison_type"] == "greater_than":
            return actual > expected
        raise ValueError("Unsupported SQL comparison")


def checks(services, item):
    return [services[v["gym_name"]].check(v["validation_config"]) for v in item["target"]]


def setup(client, urls, archive, item):
    services, mapping, tools = {}, {}, []
    for config in item["servers"]:
        name = config["mcp_server_name"]
        service = services[name] = Service(client, urls[name], config, archive)
        for tool in service.rpc("tools/list", {})["tools"]:
            key = tool["name"]
            if key not in item["tools"]:
                continue
            if key in mapping:
                raise ValueError(f"Duplicate MCP tool {key}")
            mapping[key] = service
            tools.append({"type": "function", "function": {
                "name": key, "description": tool.get("description") or "", "parameters": tool["inputSchema"]}})
    if set(item["tools"]) != mapping.keys():
        raise ValueError(f"Missing MCP tools {set(item['tools']) - mapping.keys()}")
    if all(checks(services, item)):
        raise ValueError(f"No-op passed {item['id']}")
    return services, mapping, tools


def valid_calls(calls):
    if not isinstance(calls, list):
        return False
    ids = set()
    for call in calls:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            return False
        key, fn = call.get("id"), call.get("function")
        if (not isinstance(key, str) or not key.strip() or key in ids
                or not isinstance(fn, dict) or not isinstance(fn.get("name"), str)
                or not fn["name"].strip() or not isinstance(fn.get("arguments"), str)):
            return False
        ids.add(key)
    return True


def _matches_schema_type(value, expected_type):
    types = expected_type if isinstance(expected_type, list) else [expected_type]
    for kind in types:
        if kind == "null" and value is None:
            return True
        if kind == "boolean" and isinstance(value, bool):
            return True
        if kind == "integer" and type(value) is int:
            return True
        if kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if kind == "string" and isinstance(value, str):
            return True
        if kind == "array" and isinstance(value, list):
            return True
        if kind == "object" and isinstance(value, dict):
            return True
    return False


def _validate_args_schema(arguments, schema):
    if not isinstance(schema, dict):
        return True
    required = schema.get("required") or []
    if any(key not in arguments for key in required):
        return False
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    if schema.get("additionalProperties") is False and any(key not in props for key in arguments):
        return False
    for key, val in arguments.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue
        if "type" in spec and not _matches_schema_type(val, spec["type"]):
            return False
        if "enum" in spec and not any(isinstance(val, bool) == isinstance(e, bool) and val == e for e in spec["enum"]):
            return False
    return True


def parse_batch(calls, tools):
    """Reject an incoherent batch before dispatching any write."""
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate tool argument")
        return fields

    schemas = {t["function"]["name"]: t["function"].get("parameters") for t in tools}
    batch = []
    for call in calls:
        fn = call["function"]
        try:
            arguments = json.loads(fn["arguments"], object_pairs_hook=unique_fields)
            json.dumps(arguments, allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            return None
        if not isinstance(arguments, dict) or fn["name"] not in schemas:
            return None
        if not _validate_args_schema(arguments, schemas[fn["name"]]):
            return None
        batch.append((fn["name"], arguments))
    return batch


def agent(item, client, args, payload, tools, invoke):
    messages = [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}]
    counts = {"input": 0, "output": 0, "reasoning": 0}
    start = time.perf_counter()
    status = "turn_limit"
    error_detail = None
    served_model = None
    turns_used = 0
    auth_mode = str(getattr(args, "auth_mode", "") or "")
    api_key = str(getattr(args, "api_key", "") or "")
    api_key_env = str(getattr(args, "api_key_env", "") or "")
    if auth_mode == "none":
        tok = api_key if (api_key and api_key != "local") else ""
    elif api_key and api_key != "local":
        tok = api_key
    elif api_key_env:
        tok = os.environ.get(api_key_env, "")
    else:
        tok = os.getenv("OPENLLMS_API_KEY", "")
    req_headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    for turn in range(1, MAX_TURNS + 1):
        remaining = args.timeout - (time.perf_counter() - start)
        if remaining <= 0:
            status = "timeout"
            break
        turns_used = turn
        try:
            r = client.post(args.url + "/chat/completions", timeout=remaining,
                            headers=req_headers,
                            json=dict(payload, model=args.model, messages=messages, tools=tools))
            body = r.raise_for_status().json()
        except httpx.TimeoutException:
            status = "timeout"
            break
        except httpx.HTTPStatusError as exc:
            status = "error"
            error_detail = f"HTTP {exc.response.status_code}"
            break
        except httpx.HTTPError as exc:
            status = "error"
            error_detail = type(exc).__name__
            break
        except (ValueError, KeyError, TypeError) as exc:
            status = "error"
            error_detail = type(exc).__name__
            break
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            if isinstance(body, dict) and isinstance(choices, list) and len(choices) > 1:
                raise ValueError("Expected exactly one agent choice")
            status = "error"
            error_detail = "MalformedBody"
            break
        served_model = check_model([{"served_model": served_model}, {"served_model": body.get("model")}])
        if body.get("error") is not None or choices[0].get("index", 0) != 0:
            raise ValueError("Expected exactly one agent choice")
        choice = choices[0]
        msg = choice.get("message")
        if not isinstance(msg, dict) or "finish_reason" not in choice:
            status = "error"
            error_detail = "MalformedBody"
            break
        for key, value in usage_counts(body.get("usage"), payload.get("max_tokens")).items():
            counts[key] = counts[key] + value if counts[key] is not None and value is not None else None
        messages.append(msg)
        if choice["finish_reason"] in ("length", "max_tokens"):
            status = "cut"
            break
        if choice["finish_reason"] == "content_filter":
            status = "content_filter"
            break
        if choice["finish_reason"] not in ("stop", "tool_calls"):
            raise ValueError("Unsupported agent finish reason")
        calls = msg.get("tool_calls")
        if calls is None:
            calls = []
        if not valid_calls(calls) or msg.get("function_call"):
            status = "format"
            break
        if not calls:
            status = "finished" if choice["finish_reason"] == "stop" else "format"
            break
        batch = parse_batch(calls, tools)
        timed_out = False
        for i, call in enumerate(calls):
            remaining = args.timeout - (time.perf_counter() - start)
            if remaining <= 0:
                status = "timeout"
                timed_out = True
                break
            if batch is None:
                result = {"error": "Invalid tool or arguments. No calls in this batch ran."}
            else:
                key, arguments = batch[i]
                try:
                    result = invoke(key, arguments, remaining)
                except httpx.TimeoutException:
                    status = "timeout"
                    timed_out = True
                    break
                except httpx.HTTPError as exc:
                    result = {"isError": True, "error": f"Tool transport error: {type(exc).__name__}"}
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    result = {"isError": True, "error": f"Tool error: {type(exc).__name__}"}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        if timed_out:
            break
    if status == "turn_limit" and turns_used < MAX_TURNS and time.perf_counter() - start > args.timeout:
        status = "timeout"
    if status in ("timeout", "error"):
        counts = dict.fromkeys(counts)
    row = dict(counts, id=item["id"], seconds=time.perf_counter() - start, status=status,
               turns=turns_used, transcript=messages[2:], served_model=served_model)
    if error_detail is not None:
        row["error"] = error_detail
    return row


def trial(item, state, client, args, payload):
    services, mapping, tools = state

    def invoke(key, arguments, remaining):
        return mapping[key].rpc("tools/call", {"name": key, "arguments": arguments},
                                timeout=max(1.0, min(45.0, remaining)))

    row = agent(item, client, args, payload, tools, invoke)
    verify_start = time.perf_counter()
    row["checks"] = checks(services, item)
    row["verifier_s"] = time.perf_counter() - verify_start
    row["verifier_pass_rate"] = round(sum(row["checks"]) / len(row["checks"]), 4) if row["checks"] else 0.0
    passed = bool(row["checks"]) and all(row["checks"])
    if row["status"] == "finished":
        row["status"] = "pass" if passed else "wrong"
    elif row["status"] == "turn_limit" and passed:
        row["status"] = "pass"
        row["hit_turn_limit"] = True
    return row


def check_control(item, services, mapping):
    from mac_ops_controls import exercise
    exercise(item, mapping)
    passed = checks(services, item)
    if not passed or not all(passed):
        raise ValueError(f"EnterpriseOps control failed for {item['id']}: {passed}")
    print(f"Passed {len(passed)} SQL checks", flush=True)


def run(items, args, payload, preflight=False):
    rows = []
    with (zipfile.ZipFile(asset("seeds", args.cache)) as archive, gyms() as urls,
          httpx.Client(trust_env=False, timeout=45) as client):
        for item in items:
            print("EnterpriseOps", item["id"], flush=True)
            state = setup(client, urls, archive, item)
            if preflight:
                check_control(item, state[0], state[1])
            else:
                rows.append(trial(item, state, client, args, payload))
    return rows, sum(r["seconds"] for r in rows)
