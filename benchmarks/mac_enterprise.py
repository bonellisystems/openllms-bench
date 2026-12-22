"""EnterpriseOps-Gym oracle tools. Synthetic services only, no external accounts."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import time
import uuid
import zipfile
from contextlib import contextmanager

import httpx

try:
    from mac_panels import asset
    from quant_compare import _TRANSIENT_HTTP, check_model, usage_counts
except ImportError:
    from benchmarks.mac_panels import asset
    from benchmarks.quant_compare import _TRANSIENT_HTTP, check_model, usage_counts

# Official project images currently ship amd64. Use Docker emulation on Apple Silicon.
IMAGES = {
    "gym-calendar": ("calendar", 8003, "994c5421a6dd065861bc7f813a177f6d408875e9df60fe8d012959bc4510da02"),
    "gym-email-mcp": ("email", 8005, "69c2081fe4ab0962b86233f9fb52b307b8ad0019f6746ba64ce75851036201cd"),
    "gym-google-drive-mcp": ("drive", 8005, "3475962fcf6da7675e194dbf138de01fa3e96134a302ad47316e4111a5e63f32"),
    "sn-csm-server": ("csm", 8005, "eaa456ac9aa85728426e7d3813a0bbca0949d6a8695be30e26f03894e6e6b189"),
}
MAX_TURNS = 24
_UNSET = object()


def check_docker_daemon(timeout_s: float = 8.0) -> tuple[bool, str]:
    """Return (available, version_or_actionable_reason) without raising."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False, "Docker CLI not found on PATH — install Docker Desktop and retry."
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}|{{.OSType}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Docker daemon check timed out — verify Docker Desktop is responsive and retry."
    except OSError as exc:
        return False, f"Failed to invoke Docker CLI ({type(exc).__name__})."
    raw = (proc.stdout or "").strip()
    if proc.returncode != 0 or not raw:
        return False, "Docker daemon is not running — start Docker Desktop and retry."
    parts = raw.split("|", 1)
    ver = parts[0].strip()
    os_type = parts[1].strip().lower() if len(parts) > 1 else ""
    if not ver:
        return False, "Docker daemon is not running — start Docker Desktop and retry."
    if os_type and os_type != "linux":
        return False, "Docker Desktop is in Windows containers mode — switch to Linux containers and retry."
    return True, ver


def docker(*args):
    return subprocess.check_output(
        ["docker", *args],
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    ).strip()


def _parse_docker_port(raw_output: str) -> str:
    """Pick validated loopback address from `docker port` output (handles Windows Docker Desktop dual-binds)."""
    lines = [ln.strip() for ln in (raw_output or "").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("docker port returned no published address")
    ipv4: list[str] = []
    ipv6: list[str] = []
    wildcard_v6: list[str] = []
    for ln in lines:
        if ln.startswith("[::1]:"):
            port_s = ln[len("[::1]:"):]
            if port_s.isdigit() and 1 <= int(port_s) <= 65535:
                ipv6.append(f"[::1]:{int(port_s)}")
        elif ln.startswith("[::]:"):
            port_s = ln[len("[::]:"):]
            if port_s.isdigit() and 1 <= int(port_s) <= 65535:
                wildcard_v6.append(f"[::1]:{int(port_s)}")
        elif ln.startswith(":::"):
            port_s = ln[len(":::"):]
            if port_s.isdigit() and 1 <= int(port_s) <= 65535:
                wildcard_v6.append(f"[::1]:{int(port_s)}")
        elif ln.startswith("127.0.0.1:") or ln.startswith("0.0.0.0:"):
            port_s = ln.split(":", 1)[1]
            if port_s.isdigit() and 1 <= int(port_s) <= 65535:
                ipv4.append(f"127.0.0.1:{int(port_s)}")
    chosen = ipv4 or ipv6 or wildcard_v6
    if not chosen:
        raise RuntimeError(f"docker port returned unsupported binding(s): {lines!r}")
    return chosen[0]


@contextmanager
def gyms():
    ok, info = check_docker_daemon()
    if not ok:
        raise RuntimeError(info)
    ids, urls = [], {}
    try:
        for name, (domain, port, sha) in IMAGES.items():
            image = f"shivakrishnareddyma225/enterpriseops-gym-mcp-{domain}@sha256:{sha}"
            cname = f"openllms-gym-{domain}-{uuid.uuid4().hex[:12]}"
            ids.append(cname)
            lbl_args = ["--label", f"openllms.run_id={os.environ['OPENLLMS_RUN_ID']}"] if os.environ.get("OPENLLMS_RUN_ID") else []
            cid = docker("run", "-d", "--rm", "--name", cname, "--platform", "linux/amd64",
                         "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=256",
                         *lbl_args, "-p", f"127.0.0.1::{port}", image)
            urls[name] = "http://" + _parse_docker_port(docker("port", cid, str(port)))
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
            body = _UNSET
            req_json = dict(payload, model=args.model, messages=messages, tools=tools)
            deadline = time.monotonic() + max(0.001, remaining)
            for attempt in range(4):
                try_rem = deadline - time.monotonic()
                if try_rem <= 0:
                    raise httpx.TimeoutException("Turn budget exceeded")
                try:
                    r = client.post(args.url + "/chat/completions", timeout=try_rem,
                                    headers=req_headers, json=req_json)
                except httpx.TransportError:
                    rem_after = deadline - time.monotonic()
                    if attempt == 3 or rem_after <= 1.0:
                        raise
                    time.sleep(min(30.0, (2 ** attempt) + random.uniform(0.1, 0.6), rem_after - 0.5))
                    continue
                if getattr(r, "status_code", None) in _TRANSIENT_HTTP and attempt < 3:
                    rem_after = deadline - time.monotonic()
                    if rem_after > 1.0:
                        wait_s = min(30.0, (2 ** attempt) + random.uniform(0.1, 0.6))
                        ra = getattr(r, "headers", {}).get("Retry-After", "").strip()
                        if ra:
                            try:
                                wait_s = max(0.5, float(ra))
                            except ValueError:
                                pass
                        wait_s = min(wait_s, 30.0, rem_after - 0.5)
                        if wait_s > 0:
                            time.sleep(wait_s)
                            continue
                body = r.raise_for_status().json()
                break
            if body is _UNSET:
                raise httpx.TimeoutException("Turn budget exceeded")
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
            status = "error"
            error_detail = "MultipleChoices" if (isinstance(body, dict) and isinstance(choices, list) and len(choices) > 1) else "MalformedBody"
            break
        if body.get("error") is not None or choices[0].get("index", 0) != 0:
            status = "error"
            error_detail = "UpstreamErrorBody" if body.get("error") is not None else "UnexpectedChoiceIndex"
            break
        try:
            served_model = check_model([{"served_model": served_model}, {"served_model": body.get("model")}])
        except ValueError:
            status = "error"
            error_detail = "InconsistentServedModel"
            break
        choice = choices[0]
        msg = choice.get("message")
        if not isinstance(msg, dict) or "finish_reason" not in choice:
            status = "error"
            error_detail = "MalformedBody"
            break
        if msg.get("role") not in (None, "assistant"):
            status = "error"
            error_detail = "UnexpectedRole"
            break
        eff_cap = payload.get("max_tokens") or payload.get("max_completion_tokens")
        for key, value in usage_counts(body.get("usage"), eff_cap).items():
            counts[key] = counts[key] + value if counts[key] is not None and value is not None else None
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            parts_c: list[str] = []
            bad_block = False
            for blk in raw_content:
                if isinstance(blk, str):
                    parts_c.append(blk)
                elif isinstance(blk, dict) and blk.get("type") == "text":
                    if not isinstance(blk.get("text"), str):
                        bad_block = True
                        break
                    parts_c.append(blk["text"])
                elif isinstance(blk, dict) and blk.get("type") in ("thinking", "redacted_thinking"):
                    continue
                else:
                    bad_block = True
                    break
            if bad_block:
                status = "error"
                error_detail = "MalformedContentBlock"
                break
            norm_content = "".join(parts_c)
        elif raw_content is None or isinstance(raw_content, str):
            norm_content = raw_content
        else:
            status = "error"
            error_detail = "MalformedContentBlock"
            break
        calls = msg.get("tool_calls")
        if calls is None:
            calls = []
        norm_msg = {"role": "assistant", "content": norm_content}
        if isinstance(calls, list) and calls:
            norm_calls = []
            for tc in calls:
                if not isinstance(tc, dict):
                    norm_calls.append(tc)
                    continue
                tc_copy = dict(tc)
                if isinstance(tc_copy.get("function"), dict):
                    fn_copy = dict(tc_copy["function"])
                    if isinstance(fn_copy.get("arguments"), dict):
                        fn_copy["arguments"] = json.dumps(fn_copy["arguments"])
                    tc_copy["function"] = fn_copy
                norm_calls.append(tc_copy)
            calls = norm_calls
            norm_msg["tool_calls"] = norm_calls
        if msg.get("function_call") is not None:
            norm_msg["function_call"] = msg["function_call"]
        if msg.get("reasoning_details"):
            norm_msg["reasoning_details"] = msg["reasoning_details"]
        if (not getattr(args, "no_template_kwargs", False)) and msg.get("reasoning_content"):
            norm_msg["reasoning_content"] = msg["reasoning_content"]
        messages.append(norm_msg)
        if choice["finish_reason"] in ("length", "max_tokens"):
            status = "cut"
            break
        if choice["finish_reason"] == "content_filter":
            status = "content_filter"
            break
        if choice["finish_reason"] not in ("stop", "tool_calls"):
            status = "error"
            error_detail = f"UnsupportedFinishReason:{choice['finish_reason']}"
            break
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
