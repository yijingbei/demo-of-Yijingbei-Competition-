#!/usr/bin/env python3
"""Contestant HTTP demo with a lightweight random policy."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import random
import sys
from threading import Lock
from urllib.parse import urlsplit

PROTOCOL = "openmd-competition@0.1"
MAX_BYTES = 1024 * 1024
ROUTES = {"/reset": "reset", "/act": "act", "/close": "close"}
ZERO_USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0}
SLOTS = {}
STATE_LOCK = Lock()


def check_request(body, expected):
    if not isinstance(body, dict) or body.get("type") != expected or body.get("protocol") != PROTOCOL:
        raise ValueError("invalid protocol or request type")
    if expected == "close":
        return None, None

    obs = body.get("observation")
    slot = body.get("controller_slot_id")
    episode = body.get("episode_id")
    if not isinstance(obs, dict) or not isinstance(slot, str) or not slot:
        raise ValueError("invalid observation or controller_slot_id")
    if not isinstance(episode, str) or not episode or episode != obs.get("session_id"):
        raise ValueError("episode_id does not match observation.session_id")
    if slot != obs.get("controller_slot_id"):
        raise ValueError("controller_slot_id does not match observation.controller_slot_id")
    if not {"faction_convention", "last_receipt"} <= body.keys():
        raise ValueError("missing faction_convention or last_receipt")
    receipt = body["last_receipt"]
    if receipt is not None and not isinstance(receipt, dict):
        raise ValueError("last_receipt must be an object or null")
    tick = obs.get("tick")
    if type(tick) is not int or tick < 0:
        raise ValueError("invalid observation.tick")
    if expected == "reset" and (tick != 0 or not isinstance(body.get("public_brief"), dict)):
        raise ValueError("reset requires tick 0 and public_brief")
    return (episode, slot), tick


def random_batch(observation, allow_hold, request_digest):
    """Choose between no new command and holding one controlled simulation entity."""
    controlled = set(observation.get("controlled_entity_ids") or ())
    eligible = sorted({entity["entity_id"] for entity in observation.get("own_entities") or ()
                       if entity.get("entity_id") in controlled
                       and (entity.get("capability_flags") or {}).get("dynamics")})
    faction = observation.get("observer_faction_id")
    if not allow_hold or not eligible or not faction:
        return None

    rng = random.Random(request_digest)
    if not rng.choice((False, True)):
        return None

    entity_id = rng.choice(eligible)
    tick = observation["tick"]
    slot = observation["controller_slot_id"]
    decision_id = f"demo.random.{slot}.{tick}"
    window = {"faction_id": faction, "based_on_tick": tick, "valid_until_tick": tick + 1}
    return {
        "schema_version": "2.0",
        "session_id": observation["session_id"],
        "batch_id": decision_id,
        "idempotency_key": decision_id,
        **window,
        "persistent_commands": [{
            "schema_version": "2.0",
            "command_id": decision_id,
            "command_type": "hold",
            "entity_id": entity_id,
            **window,
            "payload": {},
        }],
        "discrete_actions": [],
    }


def respond_to(body, kind, resource_group):
    key, tick = check_request(body, kind)
    digest = None
    if key is not None:
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                               allow_nan=False)
        digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    batch = None
    with STATE_LOCK:
        if kind == "close":
            SLOTS.clear()
        else:
            if kind == "reset":
                allow_hold = "hold" in (body["public_brief"].get("available_actions") or ())
            else:
                previous = SLOTS.get(key)
                if previous is None or tick <= previous[0]:
                    raise ValueError("act requires reset and an increasing tick")
                _, allow_hold = previous
            batch = random_batch(body["observation"], allow_hold, digest)
            SLOTS[key] = (tick, allow_hold)
        record = {"type": kind}
        if key is not None:
            record.update(episode_id=key[0], controller_slot_id=key[1], tick=tick,
                          payload_sha256=digest, action="hold" if batch else "no_action")
        print(json.dumps(record, ensure_ascii=False), file=sys.stderr, flush=True)

    reply = {"protocol": PROTOCOL, "batch": batch}
    if kind != "close" and resource_group == "api":
        reply["usage"] = ZERO_USAGE
    return reply


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, value):
        raw = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if urlsplit(self.path).path != "/healthz":
            self.reply(404, {"error": "unknown endpoint"})
            return
        self.reply(200, {"status": "ok", "protocol": PROTOCOL,
                         "resource_group": self.server.resource_group})

    def do_POST(self):
        kind = ROUTES.get(urlsplit(self.path).path)
        if kind is None:
            self.reply(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            status = 413 if length > MAX_BYTES else 400
            self.reply(status, {"error": "invalid request length"})
            return
        self.connection.settimeout(5)
        try:
            body = json.loads(self.rfile.read(length))
            response = respond_to(body, kind, self.server.resource_group)
        except (UnicodeError, ValueError, TimeoutError) as error:
            self.reply(400, {"error": str(error)})
            return
        # Online action replies have a fixed schema, even for API-backed policies.
        if kind in ("reset", "act"):
            response = {
                "protocol": response["protocol"],
                "batch": response["batch"],
            }
        self.reply(200, response)


def main():
    group = os.environ.get("OPENMD_RESOURCE_GROUP", "cpu")
    if group not in ("cpu", "api"):
        raise SystemExit("Choose cpu or api for OPENMD_RESOURCE_GROUP")
    host = os.environ.get("OPENMD_AGENT_HOST", "0.0.0.0")
    port = int(os.environ.get("OPENMD_AGENT_PORT", "8700"))
    with ThreadingHTTPServer((host, port), Handler) as httpd:
        httpd.resource_group = group
        print(json.dumps({"listening": httpd.server_port, "resource_group": group,
                          "note": "resource_group is startup configuration only. "
                                  "/reset and /act replies contain only protocol and batch."}),
              file=sys.stderr, flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
