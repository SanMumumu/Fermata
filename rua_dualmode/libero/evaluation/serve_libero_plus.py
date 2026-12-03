"""Versioned inference endpoint for one shared OFT instance. No import-time model dependencies."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from rua_dualmode.libero.benchmark.libero_plus.config import BASE, CFG, CKPT, RELEASE, ROOT, policy_identity, agent_wire, harness_variant, require_permit, require_prefix, revision
from rua_dualmode.libero.benchmark.libero_plus.rpc import Service, Transport
from rua_dualmode.libero.evaluation.weights import file_sha256


class SharedPolicy:
    def __init__(self, adapter, permit):
        require_permit(permit, "policy")
        require_prefix("policy")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        identity = policy_identity(adapter)
        paths = {
            ROOT / BASE / p: RELEASE["files"][p]["sha256"]
            for p in [CKPT, "config.yaml", "dataset_statistics.json"]
        }
        folder = None
        if identity["adapter"] is not None:
            folder = ROOT / identity["adapter"]
            paths[folder / "adapter_model.safetensors"] = identity["adapter_sha256"]
            paths[folder / "adapter_config.json"] = identity["adapter_config_sha256"]
        for path, sha in paths.items():
            if file_sha256(path) != sha:
                raise ValueError(f"Release mismatch {path}")
        provenance = json.loads((ROOT / "configs/provenance.json").read_text())["commits"]
        for folder_name, key in [("starVLA", "starVLA"), ("vla-evaluation-harness", "evaluation")]:
            if revision(ROOT / "upstream" / folder_name) != provenance[key]:
                raise ValueError(f"Policy dependency mismatch: {folder_name}")
        from rua_dualmode.server.dual_mode_policy import StarVLAPolicy

        self.policy = StarVLAPolicy("OFT", plus_permit=permit)
        if folder is not None:
            self.policy.attach_agent_adapter(path=folder, trainable=False)
        self.policy.framework.eval()

    def act(self, observation, history):
        from rua_dualmode.server.native_forward import native_actions

        return native_actions(self.policy.action_batch([observation.policy_obs()]), 1)[0]["actions"]

    def agent(self, observation, history, tool_feedback):
        if not self.policy.has_adapter:
            raise ValueError("The original OFT baseline has no Agent LoRA")
        from PIL import Image
        from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import decode_image
        from rua_dualmode.libero.agent_harness import program_wire as program_wire
        from rua_dualmode.libero.agent_harness.cell_view import measured_receipt, system_prompt
        from rua_dualmode.libero.evaluation.serve_dual import generate_completion

        turns = history + tool_feedback
        def image_part(array):
            return {"type": "image", "image": Image.fromarray(array).resize((448,448))}

        if agent_wire() == "captain-measured-cells-v2":
            from rua_dualmode.libero.agent_harness.cell_view import public_cells
            first = ([decode_image(im) for im in turns[0]["initial_images"]] if turns else observation.tool_views())
            messages = [{"role":"system", "content":f"**Task: {observation.instruction}**"},
                        {"role":"user","content":[image_part(im) for im in first]}]
            for turn in turns:
                messages.append({"role":"assistant","content":"","tool_calls":[{"function":{"name":"python",
                                 "arguments":{"input":turn["program"]}}}]})
                messages.append({"role":"tool","content":[{"type":"text","text":turn["feedback"]},
                                 *(image_part(decode_image(im)) for im in turn.get("images",[]))]})
            chat = public_cells(messages, measured=True)
            variant = harness_variant()
            if variant != "H0":
                from rua_dualmode.libero.agent_harness.plus_variants import public_catalog, HINT, ASSIST_HELP
                description = "\n".join(public_catalog(variant)) + "\n" + HINT
                if variant == "H2":
                    description += "\n" + ASSIST_HELP
                chat[0]["content"][0]["text"] = system_prompt(observation.instruction, description)
        else:
            chat = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt(observation.instruction)}]}
            ]
            for turn in turns:
                receipt = [{"type": "text", "text": measured_receipt(turn["feedback"])}]
                receipt.extend(
                    {"type": "image", "image": Image.fromarray(decode_image(frame)).resize((448, 448))}
                    for frame in turn.get("images", [])
                )
                chat.extend(
                    [
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": program_wire.serialize(turn["program"], "raw")}],
                        },
                        {"role": "user", "content": receipt},
                    ]
                )
            chat.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Image.fromarray(view).resize((448, 448))}
                        for view in observation.tool_views()
                    ],
                }
            )
        stop = {
            "stop_strings": [program_wire.ending("raw")],
            "tokenizer": self.policy.vlm.processor.tokenizer,
        }
        raw, _, tokens = generate_completion(
            self.policy, chat, program_wire.opening("raw"), 1024, {"do_sample": False}, stop
        )
        try:
            return program_wire.deserialize(raw.rstrip(), "raw"), tokens
        except ValueError:
            return "", tokens


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--permit", type=Path)
    p.add_argument("--adapter", choices=("native", *CFG["adapters"]), default="native")
    p.add_argument("--perception", choices=("sam3", "molmo"))
    p.add_argument("--rpc-url", default=CFG["rpc_url"])
    args = p.parse_args(argv)
    address = urlsplit(Transport(args.rpc_url).url)
    if args.perception:
        if args.dry_run:
            print(json.dumps({"service": args.perception, "endpoint": CFG["perception"][args.perception]}))
            return
        require_permit(args.permit, "perception")
        from rua_dualmode.libero.tools.serve_reference import run

        run(args.perception, plus_permit=args.permit)
        return
    identity = policy_identity(args.adapter)
    if args.dry_run:
        print(json.dumps(identity))
        return
    require_permit(args.permit, "policy")
    service = Service(SharedPolicy(args.adapter, args.permit), identity)

    serve_http(service, address)


def serve_http(service, address):
    class Handler(BaseHTTPRequestHandler):
        def dispatch(self, body):
            try:
                response = service.handle(self.path, body)
            except (KeyError, TypeError, ValueError) as exc:
                self.send_error(400, str(exc)[:160])
                return
            except RuntimeError:
                self.send_error(500, "Policy inference failed")
                return
            data = json.dumps(response, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.dispatch(None)

        def do_POST(self):
            try:
                n = int(self.headers["Content-Length"])
                if not 0 < n <= 3 * 2**20:
                    raise ValueError("Invalid body length")
                body = json.loads(self.rfile.read(n))
            except (TypeError, ValueError):
                self.send_error(400)
                return
            self.dispatch(body)

    with ThreadingHTTPServer((address.hostname, address.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
