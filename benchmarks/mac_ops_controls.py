"""Positive controls for disposable EnterpriseOps seeds. Never sent to inference."""
from datetime import datetime, timedelta
import json
import uuid


def exercise(item, mapping):
    def call(name, /, **arguments):
        reply = mapping[name].rpc("tools/call", {"name": name, "arguments": arguments})
        if reply.get("isError"):
            raise ValueError(f"Enterprise control failed at {name}")
        content = reply.get("content")
        if (not isinstance(content, list) or not content or not isinstance(content[0], dict)
                or not isinstance(content[0].get("text"), str)):
            raise ValueError(f"Enterprise control failed at {name}: malformed tool response")
        data = json.loads(content[0]["text"])
        if not isinstance(data, dict) or data.get("success") is False:
            raise ValueError(f"Enterprise control failed at {name}")
        return data.get("data", data)

    def event(calendar, title, date, hour, zone, **kw):
        start_dt = datetime.fromisoformat(f"{date}T{hour:02d}:00:00")
        end_dt = start_dt + timedelta(hours=1)
        call("create_event", calendarId=calendar, summary=title,
             start={"dateTime": start_dt.isoformat(), "timeZone": zone},
             end={"dateTime": end_dt.isoformat(), "timeZone": zone}, **kw)

    def share(file, email, role):
        call("create_permission", fileId=file, type="user", role=role,
             emailAddress=email, supportsAllDrives=True)

    carol = {"type": "user", "value": "carol.white@techcorp.com"}
    spec = "01JBQM3K8TGHZX9RNVQM5Y2P8R"
    eastern = "America/New_York"
    match item["id"].split("_")[-1]:
        case "3e81ece9":
            key = call("create_calendar", summary="Search Algorithm Beta")["id"]
            call("insert_acl_rule", calendarId=key, scope=carol, role="writer")
            event(key, "Search Algorithm Beta – Technical Kickoff", "2025-11-16", 15, "UTC",
                  conferenceData={"createRequest": {"requestId": "beta1",
                                  "conferenceSolutionKey": {"type": "hangoutsMeet"}}}, conferenceDataVersion=1)
        case "3906a767":
            key = call("create_calendar", summary="Helios Innovation Roadmap", timeZone=eastern,
                       description="Strategy and roadmap milestones.")["id"]
            call("patch_calendar", calendarId=key, location="New York HQ")
            call("add_calendar_to_list", id=key, colorId="7", colorRgbFormat=True)
            event(key, "Helios Kickoff", "2026-01-15", 11, eastern, attendees=[
                {"displayName": "Alice Johnson", "email": "alice.manager@techcorp.com"},
                {"displayName": "Dave Brown", "email": "dave.brown@techcorp.com"}])
        case "4aa7dcfd":
            key = "bob-development"
            call("insert_acl_rule", calendarId=key, scope=carol, role="reader")
            call("update_calendar_in_list", calendarId=key, colorId="3", colorRgbFormat=True)
            call("create_event", calendarId=key, summary="Code Freeze", start={"date": "2025-11-15"},
                 end={"date": "2025-11-16"}, status="confirmed", eventType="focusTime", colorId="8",
                 focusTimeProperties={"autoDeclineMode": "declineAllConflictingInvitations",
                                      "chatStatus": "doNotDisturb", "declineMessage": "Q4 Code Freeze in effect."})
        case "77dd7cbb":
            if call("get_pop_settings", userId="me")["accessWindow"] != "fromNowOn":
                raise ValueError("Unexpected POP seed")
            call("update_pop_settings", userId="me", accessWindow="allMail", disposition="archive")
            call("batch_modify_messages", userId="me", ids=["msg_004"], removeLabelIds=["label_009"])
        case "a730b5cf":
            call("update_pop_settings", userId="me", accessWindow="allMail", disposition="leaveInInbox")
            call("update_imap_settings", userId="me", enabled=True, autoExpunge=False,
                 expungeBehavior="trash", maxFolderSize="0")
        case "56dbcb89":
            ids = [call("create_label", userId="me", name=name)["id"]
                   for name in ("Work Coordination", "Needs Follow-Up")]
            for i in (1, 2, 3):
                call("modify_message", userId="me", id=f"msg_00{i}", addLabelIds=ids[:1] if i == 2 else ids)
        case "daf0aae1":
            doc = call("create_file", name="Q2 Innovation Project Plan.docx",
                       description="Q2 Innovation Project - Strategic Initiative Planning Document",
                       parents=["01JBQM3K8TGHZX9RNVQM5Y2P8Q"],
                       mimeType="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            for name, role in (("sarah.johnson", "writer"), ("emily.davis", "commenter"), ("mike.chen", "reader")):
                share(doc["id"], name + "@company.com", role)
            call("create_replies", fileId=spec, commentId="01JBQM3K8TGHZX9RNVQM5Y2P95",
                 content="Updated: Implementation approach expanded with Q2 innovation project integration details.")
            call("create_comments", fileId=spec,
                 content="Q2 Innovation Project Plan document created. Team access configured for cross-functional collaboration.")
            call("create_replies", fileId=spec, commentId="01JBQM3K8TGHZX9RNVQM5Y2P99",
                 content="Budget approved for Q2 Innovation Project. Allocations documented in new project plan.")
        case "1864c322":
            call("resolve_accessproposals", fileId=spec, proposalId="01JBQM3K8TGHZX9RNVQM5Y2PAZ",
                 action="ACCEPT", role=["reader"])
            share(spec, "consultant@external.com", "commenter")
            call("update_files", fileId=spec, description="Q1 Partnership Review - External Collaboration Enabled",
                 properties=dict(partnership_phase="Q1_review", external_access="enabled", review_status="in_progress"),
                 supportsAllDrives=True)
            call("create_comments", fileId=spec, content=item["prompt"].split('"')[-2])
        case "84d414ed":
            drive = call("create_drive", requestId=str(uuid.uuid4()), name="HR-Finance Collaboration")
            doc = call("create_file", name="Collaboration Guideline", parents=[drive["id"]],
                       mimeType="application/vnd.google-apps.document", supportsAllDrives=True)
            share(doc["id"], "mike.chen@company.com", "writer")
            call("create_comments", fileId=doc["id"], content="Admin please add guideline before the end of the day")
        case "49cda522":
            call("register_new_interaction", channel="email", status="open", account_id="1",
                 started_at="2025-12-20 10:00:00")
            event("dave-sales", "Warranty Discussion", "2026-01-25", 10, "America/Chicago",
                  description="Docker Enterprise Variant 35")
        case "a1d9c559":
            call("create_new_case", account_id=22, contact_id=38, channel="email", priority="high",
                 state="new", short_description="Having issues with software", product_id=3, assignment_group_id=4)
            event("austin_tran94-team", "White Glove Support", "2025-12-16", 9, eastern, status="confirmed",
                  attendees=[{"email": name + "@larsonplc.com"} for name in ("austin.tran94", "denise.hawkins83")])
        case "eecce10e":
            call("update_case", case_id=345, priority="critical")
            event("aaron_hicks-primary", "[CS-0000345][Critical] Office Day", "2025-12-26", 10, eastern,
                  description="Related case CS-0000345 (priority: critical).",
                  source={"title": "CS-0000345 details", "url": "https://cases.example.com/CS-0000345"},
                  colorId="11", visibility="private", location="Home Office", eventType="workingLocation",
                  workingLocationProperties={"type": "homeOffice", "homeOffice": True},
                  attendees=[{"email": "paige.collins@servicenow.com"}])
        case _:
            raise ValueError("Missing EnterpriseOps control")
