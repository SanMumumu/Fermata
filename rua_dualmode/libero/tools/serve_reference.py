"""Launch the provenance-checked local reference services with private project ports."""
from rua_dualmode.paths import CAPTAIN_ROOT, RUA_ROOT, RUN_DIR

def run(name, *, plus_permit=None):
    import json
    import os
    from pathlib import Path
    import socket
    from rua_dualmode.libero.benchmark.libero_plus.config import CFG, ROOT, fingerprint, require_legacy, require_permit
    if plus_permit is None:
        require_legacy()
    else:
        require_permit(plus_permit, "perception")
        if name not in CFG["perception"]:
            raise PermissionError("Plus permits only SAM3 and Molmo perception tools")

    root=RUA_ROOT
    spec=RUN_DIR/'baseline_repro'/('rl_round300' if name=='policy' else 'perception')/(name+'.process.json')
    argv=json.loads(spec.read_text())['argv']
    if plus_permit is not None and fingerprint(argv) != CFG["perception_launch_sha256"][name]:
        raise ValueError("Perception service launch record changed")
    port={'sam3':21114,'molmo':21122,'policy':21600}[name]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',port))
    argv[argv.index('--port')+1]=str(port)
    cache=RUN_DIR / 'cache'
    os.environ.update(VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_CACHE_ROOT=str(cache/'vllm'),
                      TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),HF_MODULES_CACHE=str(cache/'hf_modules'))
    os.chdir(CAPTAIN_ROOT / 'harness')
    print(json.dumps({'command':argv,'gpu':os.environ['CUDA_VISIBLE_DEVICES']}),flush=True)
    os.execv(argv[0],argv)


if __name__ == "__main__":
    import sys
    run(sys.argv[1])
