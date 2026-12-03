"""Loopback-only stateless inference RPC. Retries are bounded to the same service incarnation."""

from __future__ import annotations

from collections import OrderedDict
import http.client
import json
import math
import threading
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .config import CFG, fingerprint
from .observation_adapter import Observation, decode_image, native_chunk, wire_image

SCHEMA = "libero-plus.policy.v1"


class PolicyError(RuntimeError):
    pass


class PolicyDeadline(PolicyError):
    """The episode budget expired before the policy could return a usable reply."""


class Transport:
    def __init__(self, url):
        u = urlsplit(url)
        if (u.scheme, u.hostname, u.path) != ("http", "127.0.0.1", "") or not u.port or u.username:
            raise ValueError("Expected loopback http://127.0.0.1:PORT")
        self.url = url
        self.opener = build_opener(ProxyHandler({}))

    def __call__(self, route, body, timeout):
        request = Request(
            self.url + route,
            data=None if body is None else json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            raise PolicyError(f"Policy rejected {route}: HTTP {exc.code}") from exc


def check_feedback(history, native_cells=False):
    if not isinstance(history, list) or len(history) > 5:
        raise ValueError("Expected bounded public Python history")
    n_images = 0
    for index, turn in enumerate(history):
        allowed = {"program", "feedback", "images"}
        if native_cells and index == 0:
            allowed.add("initial_images")
        if (
            not isinstance(turn, dict)
            or set(turn) - allowed
            or not all(isinstance(turn.get(k), str) for k in ("program", "feedback"))
            or not isinstance(turn.get("images", []), list)
        ):
            raise ValueError("Malformed public Python turn")
        for encoded in turn.get("images", []) + turn.get("initial_images", []):
            n_images += 1
            if n_images > (6 if native_cells else 2):
                raise ValueError("Oversized Python image feedback")
            decode_image(encoded)


class Service:
    """One immutable loaded policy. Deduplicate lost responses, serialize LoRA access."""

    def __init__(self, policy, identity):
        self.policy = policy
        self.hello = {"schema": SCHEMA, "identity": identity, "instance": uuid.uuid4().hex}
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    def handle(self, route, body):
        if route == "/version" and body is None:
            return self.hello
        if (
            route not in ("/act", "/agent", "/lite")
            or not isinstance(body, dict)
            or set(body) != {"schema", "instance", "id", "observation", "history"}
            or body["instance"] != self.hello["instance"]
            or body["schema"] != SCHEMA
        ):
            raise ValueError("Invalid policy request or changed service")
        key = str(uuid.UUID(body["id"]))
        content_hash = fingerprint([route, body])
        with self.lock:
            if key in self.cache:
                old_hash, response = self.cache[key]
                if old_hash != content_hash:
                    raise ValueError("Request ID reused with different input")
                return response
            obs = Observation.from_wire(body["observation"])
            history = body["history"]
            if route == "/lite":
                from rua_dualmode.libero.agent_harness.lite_wire import WIRE, public_context
                if self.hello["identity"].get("adapter_wire") != WIRE or not isinstance(history, dict) or set(history) != {"executed_actions", "turns"}:
                    raise ValueError("Expected a Lite policy and public Lite history")
                history = public_context(history["executed_actions"], history["turns"])
            else:
                check_feedback(history, self.hello["identity"].get("adapter_wire") == "captain-measured-cells-v2")
            start = time.monotonic()
            if route == "/act":
                if history:
                    raise ValueError("Native head has no Python history")
                value = {"chunk": native_chunk(self.policy.act(obs, ())).tolist()}
            else:
                if route == "/lite":
                    code, tokens = self.policy.lite(obs, history)
                else:
                    code, tokens = self.policy.agent(obs, history[:-1], history[-1:] or [])
                value = {"program": code, "tokens": tokens}
            inference_end = time.monotonic()
            response = {**self.hello, "id": key, "inference_s": inference_end - start,
                        "server_start_mono_s": start, "server_end_mono_s": inference_end, **value}
            self.cache[key] = (content_hash, response)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
            return response


class Client:
    def __init__(self, identity, transport, *, timeout=CFG["rpc_timeout_s"], reconnects=CFG["reconnects"]):
        if not 0 < timeout < float("inf") or reconnects not in (0, 1):
            raise ValueError("Invalid RPC limits")
        self.identity, self.transport = identity, transport
        self.timeout, self.reconnects = timeout, reconnects
        self.instance = None
        self.calls = []
        self.deadline = float("inf")

    def remaining(self):
        remaining = min(self.timeout, self.deadline - time.monotonic())
        if remaining <= 0:
            raise PolicyDeadline("Episode deadline")
        return remaining

    def hello(self):
        msg = self.transport("/version", None, self.remaining())
        if (
            msg.get("schema") != SCHEMA
            or msg.get("identity") != self.identity
            or not msg.get("instance")
            or (self.instance and msg["instance"] != self.instance)
        ):
            raise PolicyError("Policy identity or service incarnation mismatch")
        self.instance = msg["instance"]

    def request(self, mode, obs, turns):
        start = time.monotonic()
        record = {"mode": mode, "id": str(uuid.uuid4()), "reconnects": 0, "ok": False, "start_mono_s": start}
        try:
            for attempt in range(self.reconnects + 1):
                try:
                    if self.instance is None or attempt:
                        self.hello()
                    body = {
                        "schema": SCHEMA,
                        "instance": self.instance,
                        "id": record["id"],
                        "observation": obs.wire(),
                        "history": turns,
                    }
                    msg = self.transport("/" + mode.lower(), body, self.remaining())
                    break
                except (TimeoutError, ConnectionError, URLError, http.client.IncompleteRead) as exc:
                    cause = exc.reason if isinstance(exc, URLError) else exc
                    if isinstance(cause, TimeoutError) and time.monotonic() >= self.deadline:
                        raise PolicyDeadline(f"{mode} reply exceeded the episode deadline") from exc
                    if attempt == self.reconnects or time.monotonic() >= self.deadline:
                        raise PolicyError(f"{mode} transport exhausted") from exc
                    record["reconnects"] += 1
            if (
                msg["schema"] != SCHEMA
                or msg["id"] != record["id"]
                or msg["identity"] != self.identity
                or msg["instance"] != self.instance
                or not math.isfinite(msg["inference_s"])
                or msg["inference_s"] < 0
            ):
                raise PolicyError("Invalid or stale policy reply")
            if mode == "ACT":
                result = native_chunk(msg["chunk"])
            else:
                if not isinstance(msg["program"], str) or type(msg["tokens"]) is not int or msg["tokens"] < 0:
                    raise PolicyError("Invalid program reply")
                record["tokens"] = msg["tokens"]
                record["raw_program"] = msg["program"]
                result = msg["program"]
                if mode == "LITE" and self.identity.get("adapter_variant") in ("S5","S6","S7","S8","S7P","S6PX","S7PX","S8PX"):
                    from rua_dualmode.libero.agent_harness.lite_units import decode_program
                    from rua_dualmode.libero.agent_harness.physical_pixel_wire import contract_digest, decode_for
                    if self.identity["adapter_contract_sha256"] != contract_digest(self.identity["adapter_variant"]):
                        raise PolicyError("S5 model and execution codec differ")
                    record["raw_program"] = result
                    try:
                        result = decode_for(self.identity["adapter_variant"],result)
                    except ValueError as exc:
                        record.update(canonical_program=None, representation_error=str(exc))
                    else:
                        record.update(canonical_program=result, representation_error=None)
            record.update(ok=True, inference_s=msg["inference_s"], model_instance=self.instance)
            if "server_start_mono_s" in msg and "server_end_mono_s" in msg:
                record.update(server_start_mono_s=msg["server_start_mono_s"], server_end_mono_s=msg["server_end_mono_s"])
            return result
        except PolicyDeadline:
            record["episode_deadline"] = True
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise PolicyError(f"Malformed {mode} message: {exc}") from exc
        finally:
            record["end_mono_s"] = time.monotonic()
            record["rpc_s"] = record["end_mono_s"] - start
            self.calls.append(record)

    def act(self, observation, history=()):
        return self.request("ACT", observation, [])

    def lite(self, observation, executed_actions, turns):
        from rua_dualmode.libero.agent_harness.lite_wire import public_context
        return self.request("LITE", observation, public_context(executed_actions, turns))

    def agent(self, observation, history, tool_feedback):
        turns = list(history) + list(tool_feedback)
        native_cells = self.identity.get("adapter_wire") == "captain-measured-cells-v2"
        if native_cells and not turns:
            self.initial_images = [wire_image(v) for v in observation.tool_views()]
        left = 4 if native_cells else 2
        visible = []
        for turn in reversed(turns[-5:]):
            item = {k: turn[k] for k in ("program", "feedback")}
            if left and turn.get("images"):
                item["images"] = turn["images"][-left:]
                left -= len(item["images"])
            visible.append(item)
        if native_cells and visible:
            visible[-1]["initial_images"] = self.initial_images
        return self.request("AGENT", observation, visible[::-1])
