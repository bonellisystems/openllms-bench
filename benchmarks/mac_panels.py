"""Fixed selections for the Mac Studio benchmark. Dataset files live outside Git."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import pickletools
import threading
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import quant_compare as qc
import quant_panels as qp

IF_REV = "36e538d6c7fd293a810c662db36f2e359f87855d"
AA = "ArtificialAnalysis/AA-Omniscience-Public-v1.1/resolve/1f9cbcec472000b28f9782205f1ef9498b45bd21/"
GYM = "ServiceNow-AI/EnterpriseOps-Gym/resolve/c8e538eae8a6205294f0a86675fefdc1fac408f6/oracle/"
CAD = "BenchCAD/BenchCAD/resolve/5919f578ab09ec283603a082fab07c7639ab56eb/"
CALENDAR_CONTROL = "task_20251124_112741_995_0a0bf089_3906a767"
EMAIL_CONTROL = "task_20251125_150631_436_e5bf1251_77dd7cbb"
# Freeze three tasks per domain with successful write controls on the pinned images.
OPS_TASKS = {
    "calendar": ("3e81ece9", "3906a767", "4aa7dcfd"),
    "email": ("77dd7cbb", "a730b5cf", "56dbcb89"),
    "drive": ("daf0aae1", "1864c322", "84d414ed"),
    "hybrid": ("49cda522", "a1d9c559", "eecce10e"),
}
SOURCES = {
    "ifbench": (f"https://raw.githubusercontent.com/allenai/IFBench/{IF_REV}/data/IFBench_test.jsonl",
                "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a"),
    "omniscience": (AA + "AA-Omniscience_dataset_public.csv",
                    "f4fbdd1ddf906d16b39899f7aaf1c96375135ac8f12ab83dd1dd41997b5cc0d7"),
    "aa_templates": (AA + "README.md", "9590db711d360aa49c1aa86a71d234a7ae1715441eca5a1c3ad594e0522d954b"),
    "benchcad": (CAD + "QA/qa_2400.parquet", "a2a8d548d162cfe20c897079009e47353f31e7809e3170e176b08277e4ae870b"),
    "codeedit": (CAD + "edit-bench/data/edit_bench-00000-of-00001.parquet",
                 "99a6c8756eabee2b818518c8003b87025d2868e2e681f4bc31488f146b5513c4"),
    "cad_iou": ("https://raw.githubusercontent.com/BenchCAD/BenchCAD-main/"
                "83883c84424389e3f83bdb6c422286335f813088/benchcad_core/scoring/iou.py",
                "a53c4d4c33849a2ba2ef9dd4a8f8d3d8ca7518b2e9960d86516491e1e758c64d"),
    "livecode": ("livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
                 "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"),
    "seeds": ("https://raw.githubusercontent.com/ServiceNow/EnterpriseOps-Gym/271f2c357f763376997dfd16807fcde2474ae41b/gym_dbs.zip",
              "d947543d4fba1aabc4aade73d3df955114187b7a94da7ac825c4c31169ddab47"),
}
for domain, checksum in {
    "calendar": "73365abe51b03be87df9e407582467b0f907bba5e80ff8591ebce191aa5ae9a5",
    "email": "c4b891c2e52e92e2b568323d07bfaebd583974bd3f9d7e124b2e485506512c8b",
    "drive": "078cc58d12fa98bf0d10d727732e09f7773d2dfd817e27fcb0b6d60323f797b2",
    "hybrid": "26e8c6ffc16c19250ea13a1701fb30645ddff6a7aaae50bba00f068987ef6498",
}.items():
    SOURCES[domain] = (GYM + domain + "-00000-of-00001.parquet", checksum)

LCB_IDS = ("abc396_d", "abc397_c", "abc397_b", "abc398_c", "abc400_c", "abc400_d",
           "abc397_f", "abc399_e", "abc399_f", "arc194_b", "arc196_c", "abc398_b")


def asset(name, cache: Path):
    if name not in SOURCES:
        raise ValueError(f"Unknown panel asset {name!r}")
    url, sha = SOURCES[name]
    if not url.startswith("https:"):
        url = "https://huggingface.co/datasets/" + url
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / sha
    tmp = dest.with_name(f"{dest.name}.part.{os.getpid()}.{threading.get_ident()}")
    if dest.is_file():
        with dest.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == sha:
                return dest
        dest.unlink(missing_ok=True)
    print(f"Fetching {name}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
            while chunk := src.read(1024 * 1024):
                out.write(chunk)
        with tmp.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != sha:
                raise ValueError(f"Source checksum mismatch for {name} at {dest}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def aa_template(cache, which):
    text = asset("aa_templates", cache).read_text("utf-8")
    return text.split(f'OMNISCIENCE_{which} = """', 1)[1].split('"""', 1)[0].strip()


def omniscience(cache, full):
    template = aa_template(cache, "ANSWER_PROMPT")
    groups = defaultdict(list)
    with asset("omniscience", cache).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["domain"]].append(row)
    for domain in sorted(groups):
        rows = sorted(groups[domain], key=lambda x: qp.digest(x["question_id"]))
        for x in rows if full else rows[:5]:
            yield {"id": "aa/" + x["question_id"], "area": domain, "target": x["answer"],
                   "question": x["question"], "prompt": template.format(**x) + "\n\n" + x["question"]}


def ifbench(cache, full):
    from ifbench import instructions_registry
    rows = [json.loads(line) for line in asset("ifbench", cache).read_bytes().splitlines()]
    used = set()
    for x in sorted(rows, key=lambda r: qp.digest(r["key"])):
        first = x["instruction_id_list"][0]
        if not full and first in used:
            continue
        used.add(first)
        if not set(x["instruction_id_list"]) <= instructions_registry.INSTRUCTION_DICT.keys():
            raise ValueError("Install the pinned IFBench package before running.")
        yield {"id": f"if/{x['key']}", "area": first, "prompt": x["prompt"],
               "target": list(zip(x["instruction_id_list"], x["kwargs"], strict=True))}
        if not full and len(used) == 32:
            break


def benchcad(cache, full):
    import pyarrow.parquet as pq
    fields = ["stem", "family", "qa_id", "gt_code", "qa", "qa_level"]
    rows = pq.read_table(asset("benchcad", cache), columns=fields).to_pylist()
    used = set()
    for row in sorted(rows, key=lambda x: qp.digest(x["qa_id"])):
        if not full and (row["stem"] in used or row["qa_level"] not in {"L3", "L4"}):
            continue
        used.add(row["stem"])
        question = json.loads(row["qa"])
        yield {"id": "cad/" + row["qa_id"], "area": row["family"], "part": row["stem"],
               "target": question["answer"], "prompt": "Read the CadQuery code below.\n\n" +
               row["gt_code"] + "\n\n" + question["question"] +
               "\nReturn only one number. Round to four decimal places if needed. "
               "Use 1 for yes and 0 for no. Use the code's units."}
        if not full and len(used) == 24:
            break


def codeedit(cache):
    import pyarrow.parquet as pq
    asset("cad_iou", cache)
    table = pq.read_table(asset("codeedit", cache))
    families, counts = set(), defaultdict(int)
    for row in sorted(table.to_pylist(), key=lambda r: qp.digest(r["record_id"])):
        group = row["category"]
        if row["record_id"] == "spline_hub_extrude_f130":
            # The supplied original throws a BRep construction error on CadQuery 2.8.
            continue
        if row["family"] in families or counts[group] == 2 or not 0.1 < row["iou"] < 0.9:
            continue
        families.add(row["family"])
        counts[group] += 1
        yield {"id": "edit/" + row["record_id"], "area": group, "instruction": row["instruction"],
               "prompt": "Edit the CadQuery program as instructed. Output only complete Python code. "
                         "Leave the final solid in result. show_object is available.\n\n" +
                         row["instruction"] + "\n\n" + row["orig_code"],
               "original": row["orig_code"], "reference": row["gt_code"],
               "target": base64.b64encode(row["gt_step"]).decode(), "baseline": row["iou"]}


def decode_cases(encoded):
    # The release wraps a JSON string in a pickle. Only read literal strings.
    # Never load an object or invoke any pickle opcode.
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    strings = []
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"):
            strings.append(arg)
        elif op.name not in ("PROTO", "FRAME", "MEMOIZE", "STOP"):
            raise ValueError("Unexpected LiveCodeBench encoding")
    if len(strings) != 1:
        raise ValueError("Missing private cases")
    return json.loads(strings[0])


def livecode(cache):
    rows = {}
    with asset("livecode", cache).open(encoding="utf8") as f:
        for line in f:
            x = json.loads(line)
            if x["question_id"] in LCB_IDS:
                rows[x["question_id"]] = x
    for key in LCB_IDS:
        x = rows[key]
        cases = json.loads(x["public_test_cases"]) + decode_cases(x["private_test_cases"])
        if len(cases) < 41 or any(t["testtype"] != "stdin" for t in cases):
            raise ValueError(f"Unexpected LiveCodeBench cases for {key}")
        yield {"id": "lcb/" + key, "area": x["difficulty"], "target": cases,
               "prompt": x["question_content"] + "\nWrite a complete Python 3.12 program using only "
               "the standard library. Read stdin and write stdout. Return only the program."}


def enterprise(cache):
    import pyarrow.parquet as pq
    with zipfile.ZipFile(asset("seeds", cache)) as db:
        for area, ids in OPS_TASKS.items():
            for row in pq.read_table(asset(area, cache)).to_pylist():
                if row["task_id"].split("_")[-1] not in ids:
                    continue
                servers = json.loads(row["gym_servers_config"])
                checks, seen = [], set()
                for rule in json.loads(row["verifiers"]):
                    key = qp.digest([rule["gym_name"], rule["verifier_type"], rule["validation_config"]])
                    if key not in seen:
                        seen.add(key)
                        checks.append(rule)
                if row["task_id"].endswith("_84d414ed"):
                    # The four source checks accept the file and comment on unrelated drives.
                    checks.append(dict(checks[0], validation_config=dict(
                        query="""SELECT COUNT(*) FROM files f
                                 JOIN drives d ON d.id = f.drive_id JOIN comments c ON c.file_id = f.id
                                 WHERE d.name = 'HR-Finance Collaboration' AND f.name = 'Collaboration Guideline'
                                 AND f.trashed = 0 AND c.deleted = 0
                                 AND c.content = 'Admin please add guideline before the end of the day'""",
                        comparison_type="greater_than", expected_value=0)))
                if row["task_id"] == EMAIL_CONTROL:
                    # The seed already has POP enabled for new mail only. The verifier
                    # requires all mail, so make the requested change unconditional.
                    row["user_prompt"] = row["user_prompt"].replace(
                        "if its off then pls just turn it on", "pls set POP access")
                if row["task_id"] == CALENDAR_CONTROL:
                    # This service stores naive timestamps as "YYYY-MM-DD HH:MM:SS.ffffff".
                    # Keep the exact date and times. Compare like representations.
                    rule = checks[3]["validation_config"]
                    for hour in ("11", "12"):
                        old = f"'2026-01-15T{hour}:00:00'"
                        if old not in rule["query"]:
                            raise ValueError("Unexpected calendar verifier")
                        rule["query"] = rule["query"].replace(old, f"'2026-01-15 {hour}:00:00.000000'")
                if area == "hybrid" and {s["mcp_server_name"] for s in servers} != {"gym-calendar", "sn-csm-server"}:
                    continue
                if (not checks or any(s["seed_database_file"] not in db.namelist() for s in servers)
                        or any(v["verifier_type"] != "database_state" or
                               v["validation_config"]["comparison_type"] not in ("equals", "greater_than")
                               for v in checks)):
                    continue
                yield {"id": "ops/" + row["task_id"], "area": area, "system": row["system_prompt"],
                       "prompt": row["user_prompt"], "servers": servers, "target": checks,
                       "tools": row["selected_tools"]}


COUNTS = {"screen": 64, "holdout": 256, "svg": 8, "ifbench": 32, "ifbench-all": 300,
          "omniscience": 30, "omniscience-all": 300, "benchcad": 24, "benchcad-all": 2400,
          "livecode": 12, "enterprise": 12, "codeedit": 10}

# Freeze the selected IDs, prompts, order, tools and verifier inputs as a unit.
PANEL_DIGESTS = {
    "ifbench": "6587b163b3dd1fb3bc3b6bffb4ce1a09c6f9cb00f48eaa648d1d540b9d15d0d9",
    "ifbench-all": "5e3a7193abe186034eeab841eb99f904223e621e831441ff081838ac372692d2",
    "omniscience": "cadb4239afecc45092d947808290f917610260eb520486ba3d2a0cdc02eb421c",
    "omniscience-all": "7366defb3db63050da5e114f94ae043a8ee27981e8e67034b312f7ba7dafcada",
    "benchcad": "b937f10dcf11789b615154882dd60f88f0bf1e6de6f7cbca5d8b7e5fd4bea987",
    "benchcad-all": "18b7dab22ce520bb3143d5d47e2b93475399fecdaa8b0f696bbce8a71b354f95",
    "enterprise": "9393f794d4796391020a0bafd3b5aca65d7deaa913c28bb383c4bf1a0c4d6583",
    "livecode": "944efdbf71f80c93f872fd96fb0db431a07d533fea39b74a9d279212e8b93750",
    "codeedit": "d9715d26a0756ea4c4db834d8577a9fbe959529bc5efe4b4483498693e4794a4",
}


# Offline reports cannot rely on access to the dataset cache. Verify the full
# panel digest together with the expected ordered IDs and area assignments.
LAYOUTS = {
    "smoke-screen": "8f25fb7081472e72f31b3a0e80630f9c3575c7fd4ad0e3720a4040a490462292",
    "screen": "cff55d1efba875d4306d035282980aaa9d6c0f7aaf5e9ca5b51a3cb8a39e3690",
    "holdout": "28589c39af97b9fe3419a501fa6de810e92d2be363c8ef180d313521e3f9e45f",
    "svg": "53f95b59973d76b288624c6069ea34ad7bbc0494662b9d36160ba511d72b56ce",
    "smoke-ifbench": "92dc07c55a1d1736e5e17d8b61db4a1937fdba410f2034440f506f37d69cfcc6",
    "ifbench": "f66799619d24029c2791a7bdcfd1129305658d4990bcd4d0c158a633620c00ed",
    "ifbench-all": "b7fb6ff5b3198b9717d536c2eeb6260dda0a15f527736005f792d67bf9cf000c",
    "smoke-omniscience": "91ff16432b4d6230f7642e94d60bef29f6f4b1f77dc6fabd7e0e9e8966212ccd",
    "omniscience": "e67c3797640cad47eee0250dd6c6dd8fdf4ec86893bf9512396c6db7d4c3a446",
    "omniscience-all": "7ff89e737e4201b287717abde32c17ee8c049da0e17f335beb67c5a6be1fd4d5",
    "smoke-benchcad": "dbbebb4fbde79d1293efd34b24de8d34054572357ea26477a86da53223409593",
    "benchcad": "c30c2ec4e172a4a2a3df3d3352e9b722412a0157cd052bd2398dbd626e23b648",
    "benchcad-all": "bcec863c8b4a3442d12fe101a00ff1b270b6e4232cf56a713e287be91bac409a",
    "livecode": "2b6836f613d85af8dd8c566615f53afa1af57ffad020dbcac8b1ef6730c183e1",
    "enterprise": "c48127853f5e5a8e32aab6cebaede8104ecaef8b05c00bc7a0ad120615a86d24",
    "codeedit": "5f351aa2d28c2293fac7c3a5460d0a7b35a2c0494133414e36dd26f35f7ef56f",
    "terminal": "8a878cbe27ec6b795ab08049543424b33047f9f70c951467f14b709b467ca985",
    "science": "3ca1491948d926afd7bc4ba910bd56d64715366cbf8ce2965731f08fb7a8c606",
    "science-one": "3552d9375e81f62f80af7d3f31ac174bd5d822ea1f6caaf152e0cf740accaf64",
    "svg-load": "53f95b59973d76b288624c6069ea34ad7bbc0494662b9d36160ba511d72b56ce",
}


def build(panel, cache):
    if panel not in COUNTS:
        raise ValueError(f"Unknown panel {panel!r}")
    if panel in qc.PANELS:
        items = qp.prepare(panel, cache)
        qc.validate_panel(panel, items)
    elif panel == "livecode":
        items = list(livecode(cache))
    elif panel == "enterprise":
        items = list(enterprise(cache))
    elif panel == "codeedit":
        items = list(codeedit(cache))
    else:
        func = {"ifbench": ifbench, "omniscience": omniscience, "benchcad": benchcad}[panel.split("-")[0]]
        items = list(func(cache, panel.endswith("-all")))
    if len(items) != COUNTS[panel] or len({x["id"] for x in items}) != len(items):
        raise ValueError(f"Unexpected count or duplicate IDs in {panel}")
    if panel in PANEL_DIGESTS and qp.digest(items) != PANEL_DIGESTS[panel]:
        raise ValueError(f"Selection or answer key changed for {panel}")
    return items
