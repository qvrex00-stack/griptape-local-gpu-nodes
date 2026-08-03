"""
Griptape Local GPU Nodes - Install Script
model_server (port 8088) 전용: FLUX.2-klein, LaMa, Real-ESRGAN, Kontext

Usage:
    python install.py --griptape-dir "C:/Foundry/Griptape"

Or:
    set GRIPTAPE_DIR=C:/Foundry/Griptape
    python install.py
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None, check=True):
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if check and result.returncode != 0:
        print(f"  ERROR: Command failed (code {result.returncode})")
        sys.exit(1)
    return result


def find_uv():
    uv = shutil.which("uv")
    if uv:
        return uv
    candidates = [
        Path.home() / "AppData" / "Local" / "uv" / "bin" / "uv.exe",
        Path.home() / ".cargo" / "bin" / "uv.exe",
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def install_uv():
    print("  uv not found. Installing...")
    if platform.system() == "Windows":
        subprocess.run([
            "powershell", "-ExecutionPolicy", "Bypass", "-Command",
            "irm https://astral.sh/uv/install.ps1 | iex"
        ])
    else:
        subprocess.run(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])

    # PATH 업데이트
    os.environ["PATH"] = (
        str(Path.home() / "AppData" / "Local" / "uv" / "bin") + os.pathsep +
        str(Path.home() / ".cargo" / "bin") + os.pathsep +
        str(Path.home() / ".local" / "bin") + os.pathsep +
        os.environ.get("PATH", "")
    )
    uv = find_uv()
    if not uv:
        print("  ERROR: uv installed but not found. Restart terminal and retry.")
        sys.exit(1)
    return uv


def detect_gpu():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            line = result.stdout.strip().split("\n")[0]
            print(f"  GPU: {line}")
            parts = line.split(",")
            if len(parts) >= 2:
                cc = parts[1].strip().replace(".", "")
                cc_num = int(cc)
                if cc_num >= 120:
                    return "nightly_cu128"   # RTX 5000 Blackwell
                elif cc_num >= 80:
                    return "stable_cu121"    # RTX 3000/4000
                else:
                    return "stable_cu118"    # RTX 2000 이하
    except Exception:
        pass
    print("  No NVIDIA GPU detected → CPU mode")
    return "cpu"


def get_torch_cmd(uv, python, gpu_type):
    base = [uv, "pip", "install", "--python", python]
    if gpu_type == "nightly_cu128":
        return base + ["--pre", "--upgrade", "--force-reinstall",
                        "torch", "torchvision", "torchaudio",
                        "--index-url", "https://download.pytorch.org/whl/nightly/cu128"]
    elif gpu_type == "stable_cu121":
        return base + ["torch", "torchvision", "torchaudio",
                        "--index-url", "https://download.pytorch.org/whl/cu121"]
    elif gpu_type == "stable_cu118":
        return base + ["torch", "torchvision", "torchaudio",
                        "--index-url", "https://download.pytorch.org/whl/cu118"]
    else:
        return base + ["torch", "torchvision", "torchaudio"]


def main():
    parser = argparse.ArgumentParser(description="Install Griptape Local GPU Nodes (model server)")
    parser.add_argument("--griptape-dir",
                        default=os.environ.get("GRIPTAPE_DIR", ""),
                        help="Griptape installation directory (e.g. C:/Foundry/Griptape)")
    args = parser.parse_args()

    if not args.griptape_dir:
        print('ERROR: Specify --griptape-dir or set GRIPTAPE_DIR')
        print('Example: python install.py --griptape-dir "C:/Foundry/Griptape"')
        sys.exit(1)

    griptape_dir = Path(args.griptape_dir).resolve()
    repo_dir     = Path(__file__).parent.resolve()

    print(f"\nGriptape dir : {griptape_dir}")
    print(f"Repo dir     : {repo_dir}")
    print(f"Platform     : {platform.system()} {platform.machine()}")

    if not griptape_dir.exists():
        print(f"ERROR: {griptape_dir} not found")
        sys.exit(1)

    # ── [0] uv ──────────────────────────────────────────────
    print("\n[0/5] Checking uv...")
    uv = find_uv() or install_uv()
    print(f"  uv: {uv}")

    # ── [1] GPU ──────────────────────────────────────────────
    print("\n[1/5] Detecting GPU...")
    gpu_type = detect_gpu()

    # ── [2] model_server 복사 ─────────────────────────────────
    print("\n[2/5] Setting up model_server...")
    server_dst = griptape_dir / "model_server"
    server_src = repo_dir / "model_server"

    if not server_dst.exists():
        shutil.copytree(server_src, server_dst, ignore=shutil.ignore_patterns(".venv", "__pycache__"))
        print(f"  Created: {server_dst}")
    else:
        for f in ["server.py", "requirements.txt"]:
            shutil.copy2(server_src / f, server_dst / f)
        print(f"  Updated: {server_dst}")

    # ── [3] model_server .venv ────────────────────────────────
    print("\n[3/5] Setting up model_server venv...")
    venv_dir = server_dst / ".venv"
    python   = str(venv_dir / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python"))

    if not venv_dir.exists():
        run([uv, "venv", str(venv_dir), "--python", "3.12"])

    print(f"  Installing PyTorch ({gpu_type})...")
    run(get_torch_cmd(uv, python, gpu_type))

    print("  Installing requirements...")
    run([uv, "pip", "install", "--python", python,
         "-r", str(server_dst / "requirements.txt")])

    # ── [4] diffusers Qwen3 패치 ──────────────────────────────
    print("\n[4/5] Applying diffusers patches...")
    patch_script = repo_dir / "patches" / "apply_patches.py"
    run([python, str(patch_script), str(venv_dir)], check=False)

    # ── [5] 노드 파일 + JSON ──────────────────────────────────
    print("\n[5/5] Installing node files...")

    lib_dst  = griptape_dir / "libraries" / "griptape-nodes-library-model-server"
    nodes_dst = lib_dst / "nodes"
    nodes_dst.mkdir(parents=True, exist_ok=True)

    nodes_src = repo_dir / "nodes"
    node_files = [
        "local_image_generation.py",
        "local_image_inpaint.py",
        "local_image_kontext.py",
        "local_object_remover.py",
        "image_upscaler.py",
    ]
    for f in node_files:
        src = nodes_src / f
        if src.exists():
            shutil.copy2(src, nodes_dst / f)
            print(f"  Copied: {f}")
        else:
            print(f"  WARNING: {f} not found in nodes/")

    # library JSON 복사
    json_src = repo_dir / "griptape-nodes-library-model-server.json"
    json_dst = lib_dst / "griptape_nodes_library.json"
    if json_src.exists():
        shutil.copy2(json_src, json_dst)
        print(f"  Copied: griptape_nodes_library.json")

    # advanced 파일 복사 (standard lib에)
    std_lib = griptape_dir / "libraries" / "griptape-nodes-library-standard"
    adv_src = repo_dir / "advanced" / "griptape_nodes_library_advanced.py"
    adv_dst = std_lib / "griptape_nodes_library" / "griptape_nodes_library_advanced.py"
    if adv_dst.parent.exists():
        shutil.copy2(adv_src, adv_dst)
        print(f"  Copied: griptape_nodes_library_advanced.py")

    # ── 완료 ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Installation complete!")
    print("=" * 60)
    print(f"\nGPU type  : {gpu_type}")
    print(f"Library   : {lib_dst}")
    print(f"Server URL: http://127.0.0.1:8088")
    print("\nNext steps:")
    print("  1. Start Griptape Nodes")
    print("  2. Settings > Libraries > Add Library:")
    print(f"       {lib_dst}")
    print("  3. Restart Griptape → model server auto-starts")


if __name__ == "__main__":
    main()
