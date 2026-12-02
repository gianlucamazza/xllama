#!/usr/bin/env python3
"""Stage the #893 layouts on the host as hard links under stage/<model>-<layout>/
and verify every file's sha256: merged files and configs against the origin/main
manifest pins, `_xd_` files against the preregistered table (#893 comment
7351638235). Exit 1 on any mismatch. Usage: stage.py <manifest.json> <out-dir>"""
import hashlib, json, os, sys
from pathlib import Path

H = Path.home() / ".cache"
EX = H / "xllama-extdata-893"
XD = {  # preregistered sha256 of the models-v1 _xd_ assets
    "smollm2-360m-cpu-int4_xd_model.onnx": "3cc2f214f2979ab11956b5016c2c205687aefc83dc49988197e4f3a1698e1c7f",
    "smollm2-360m-cpu-int4_xd_model.onnx.data": "a4f3645ea5e0d5c75123cbed149da3e5d657d22967b60778568657b50d2644b0",
    "smollm2-1.7b-cpu-int4_xd_model.onnx": "ee9e7ccec22d95f6b4c8495d0d42c81fb71ed991075216e63b2715a556e886b5",
    "smollm2-1.7b-cpu-int4_xd_model.onnx.data": "789d531f6f35fa39053b47d765380ca9b9746c08464093b673af927af2e9dca6",
    "whisper-base-cpu-fp32_xd_encoder.onnx": "d357a48b817b6fb94fc58b03faaa2b58e1775d0e2005266dc933e2aba75d4d61",
    "whisper-base-cpu-fp32_xd_encoder.onnx.data": "8ccd5ea2e0fb922639749422daed6112a53d6ee2c0ba6c33c629ff7ab9e845f4",
    "whisper-base-cpu-fp32_xd_decoder.onnx": "e8845e2de48e12ecba74425faf580a55346808fe39d2809f2d3da49d0406f8e1",
    "whisper-base-cpu-fp32_xd_decoder.onnx.data": "bb74106e60fa00cabe5bfaa221be6bcbd0009eede6aa75dfc93d9256d659d7ec",
}
SRC = {  # catalogue id -> host dir holding the merged catalogue files
    "smollm2-360m-cpu-int4": EX / "smollm2-360m-cpu-int4-merged",
    "smollm2-1.7b-cpu-int4": EX / "smollm2-1.7b-cpu-int4-merged",
    "whisper-base-cpu-fp32": H / "xllama-asr/out/whisper-base-cpu-fp32-merged",
}
SHORT = {"smollm2-360m-cpu-int4": "s360m", "smollm2-1.7b-cpu-int4": "s1.7b",
         "whisper-base-cpu-fp32": "whisper"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def link(src, dst, want):
    got = sha(src)
    if got != want:
        sys.exit(f"MISMATCH {src}: {got} != {want}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)
    print(f"ok {dst.parent.name}/{dst.name} {got[:12]}")


def main():
    manifest, out = json.load(open(sys.argv[1])), Path(sys.argv[2])
    pins = {e["name"]: e["files"] for e in manifest["models"]}
    for model, src in SRC.items():
        for f in pins[model]:
            name = f["filename"]
            if name in ("LICENSE", "NOTICE"):
                continue
            if name.endswith(".onnx"):
                link(src / name, out / f"{SHORT[model]}-merged" / name, f["sha256"])
                for suffix in ("", ".data"):
                    asset = f"{model}_xd_{name}{suffix}"
                    link(EX / "upload" / asset, out / f"{SHORT[model]}-xd" / f"{name}{suffix}", XD[asset])
            else:  # configs: identical in both layouts
                for layout in ("merged", "xd"):
                    link(src / name, out / f"{SHORT[model]}-{layout}" / name, f["sha256"])


if __name__ == "__main__":
    main()
