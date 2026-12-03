"""Local shared OFT-50K service with a verified Lite Recovery LoRA."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from rua_dualmode.libero.agent_harness.lite_wire import VARIANTS, WIRE, build_chat
from rua_dualmode.libero.agent_harness.physical_pixel_wire import contract_digest
from rua_dualmode.libero.benchmark.libero_plus.config import policy_identity, require_permit
from rua_dualmode.libero.benchmark.libero_plus.rpc import Service, Transport
from rua_dualmode.libero.evaluation.serve_libero_plus import SharedPolicy, serve_http
from rua_dualmode.libero.evaluation.weights import file_sha256


def lite_identity(checkpoint):
    folder = Path(checkpoint).resolve()
    meta = json.loads((folder / "lite.json").read_text())
    base = policy_identity("native")
    if meta["wire"] != WIRE or meta["variant"] not in VARIANTS or meta["base_sha256"] != base["base_sha256"]:
        raise ValueError("Incompatible Lite adapter or OFT checkpoint")
    return {**base, "adapter": str(folder), "adapter_wire": WIRE, "adapter_variant": meta["variant"],
            "adapter_sha256": meta["adapter_sha256"], "adapter_config_sha256": meta["adapter_config_sha256"],
            "adapter_contract_sha256": meta["contract_sha256"]}


class LitePolicy(SharedPolicy):
    def __init__(self, identity, permit):
        super().__init__("native", permit)
        path = Path(identity["adapter"])
        if contract_digest(identity["adapter_variant"]) != identity["adapter_contract_sha256"]:
            raise ValueError("Lite API text differs from training")
        for filename, key in [("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")]:
            if file_sha256(path / filename) != identity[key]:
                raise ValueError(f"Lite adapter digest mismatch: {filename}")
        self.policy.attach_agent_adapter(path=path, trainable=False)
        self.policy.framework.eval()
        self.variant = identity["adapter_variant"]

    def lite(self, observation, context):
        chat = build_chat(self.variant, observation.instruction, observation.tool_views(), observation.proprio, context)
        return self.policy.generate(chat, max_new_tokens=112)

    def agent(self, observation, history, tool_feedback):
        raise ValueError("Use /lite for this adapter")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permit", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--rpc-url", required=True)
    args = parser.parse_args()
    require_permit(args.permit, "policy")
    address = urlsplit(Transport(args.rpc_url).url)
    identity = lite_identity(args.checkpoint)
    serve_http(Service(LitePolicy(identity, args.permit), identity), address)


if __name__ == "__main__":
    main()
