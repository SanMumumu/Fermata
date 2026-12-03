"""Shared frozen OFT /act and program-LoRA /code; the host validates all returned code."""

import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, policy_identity, require_permit
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import Observation
from rua_dualmode.libero.benchmark.libero_plus.rpc import Client, SCHEMA, Service, Transport
from rua_dualmode.libero.evaluation.serve_libero_plus import SharedPolicy, serve_http
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.training.code_recovery_contract import WIRE, build_chat, context, contract_digest, template_program


def code_identity(checkpoint, library=None):
    path = Path(checkpoint).resolve()
    meta = json.loads((path / "code_recovery.json").read_text())
    base = policy_identity("native")
    digest = contract_digest(meta["variant"], library)
    if (meta["wire"] != WIRE or meta["base_sha256"] != base["base_sha256"]
            or meta["contract_sha256"] != digest or meta["retention_inputs"] != 8):
        raise ValueError("Code checkpoint, base, or frozen skill contract changed")
    for filename, key in (("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")):
        if file_sha256(path / filename) != meta[key]:
            raise ValueError(f"Checkpoint digest mismatch: {filename}")
    return {**base, "adapter": str(path), "adapter_variant": meta["variant"], "adapter_wire": WIRE,
            "adapter_sha256": meta["adapter_sha256"], "adapter_config_sha256": meta["adapter_config_sha256"],
            "adapter_contract_sha256": digest, "adapter_max_new_tokens": meta["max_new_tokens"],
            "adapter_library_sha256": library.digest if library is not None else None}


class CodePolicy(SharedPolicy):
    def __init__(self, identity, permit, library=None):
        super().__init__("native", permit)
        self.permit = permit
        self.library = library
        self.variant = identity["adapter_variant"]
        self.limit = identity["adapter_max_new_tokens"]
        self.policy.attach_agent_adapter(path=Path(identity["adapter"]), trainable=False)
        self.policy.framework.eval()

    def code(self, obs, history):
        require_permit(self.permit, "policy")
        chat = build_chat(self.variant, obs.instruction, obs.tool_views(), obs.proprio, history, self.library)
        return self.policy.generate(chat, max_new_tokens=self.limit)

    def act(self, obs, history):
        require_permit(self.permit, "policy")
        return super().act(obs, history)


class CodeService(Service):
    """Both heads share Service.lock, incarnation and its idempotent request cache."""
    def handle(self, route, body):
        if route in ("/version", "/act"):
            return super().handle(route, body)
        if (route != "/code" or not isinstance(body, dict)
                or set(body) != {"schema", "instance", "id", "observation", "history"}
                or body["instance"] != self.hello["instance"] or body["schema"] != SCHEMA):
            raise ValueError("Invalid Code-Recovery request or service incarnation")
        key = str(uuid.UUID(body["id"]))
        signature = fingerprint([route, body])
        with self.lock:
            if key in self.cache:
                old, response = self.cache[key]
                if old != signature:
                    raise ValueError("Request ID reused with different input")
                return response
            obs = Observation.from_wire(body["observation"])
            start = time.monotonic()
            code, tokens = self.policy.code(obs, body["history"])
            end = time.monotonic()
            response = {**self.hello, "id": key, "program": code, "tokens": tokens, "inference_s": end-start,
                        "server_start_mono_s": start, "server_end_mono_s": end}
            self.cache[key] = signature, response
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
            return response


class CodeClient(Client):
    def code(self, obs, executed_actions, turns, program_history):
        raw = self.request("CODE", obs, context(executed_actions, turns, program_history))
        if self.identity["adapter_variant"] == "Code-C1-Template":
            try:
                source = template_program(json.loads(raw))
            except (ValueError, TypeError) as exc:
                self.calls[-1]["representation_error"] = str(exc)
                self.calls[-1]["canonical_program"] = ""
                # An invalid template output must never be interpreted as free-form code.
                return ""
            self.calls[-1].update(expanded_program=source, canonical_program=source)
            return source
        return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--permit", type=Path, required=True)
    p.add_argument("--rpc-url", required=True)
    args = p.parse_args()
    require_permit(args.permit, "policy")
    library = None
    if args.library:
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        library = FrozenSkillLibrary.load(args.library)
    identity = code_identity(args.checkpoint, library)
    serve_http(CodeService(CodePolicy(identity, args.permit, library), identity), urlsplit(Transport(args.rpc_url).url))


if __name__ == "__main__":
    main()
