#!/usr/bin/env python3
"""
patch_llama_server.py — model-engine içindeki sabit (hardcoded)
llama-server ve CUDA vendor yollarını dinamik hale getirir.

Yakalanan varyantlar:
  - Path.home() / ".lmstudio/.../llama-server"
  - Path.home() / ".lmstudio/.../vendor/linux-llama-cuda12-vendor-v1"
  - "~/.lmstudio/.../llama-server"
  - "/home/<user>/.lmstudio/.../llama-server"
  - "/home/<user>/.lmstudio/.../llama.cpp-...-2.23.1"                  (dizin)
  - "/home/<user>/.lmstudio/.../vendor/linux-llama-cuda12-vendor-v1"  (dizin)

Kurulan resolver'lar (dosya başına otomatik enjekte):
  _resolve_llama_server()  ->  Path       env: MODEL_ENGINE_LLAMA_SERVER / LLAMA_SERVER_PATH / LLAMA_SERVER
  _resolve_llama_dir()     ->  Path       env: MODEL_ENGINE_LLAMA_DIR
  _resolve_llama_vendor()  ->  Path       env: MODEL_ENGINE_CUDA_VENDOR / LLAMA_CUDA_VENDOR
Sonra shutil.which("llama-server") ve en son eski sabit yol (fallback).

Kullanım:
  python3 patch_llama_server.py              # dry-run
  python3 patch_llama_server.py --apply      # yamala (.bak ile)
  python3 patch_llama_server.py --revert     # son .bak'lardan geri al
"""
import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path.home() / "Documents/soft/model-engine"

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "node_modules", "build", "dist",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".tox", ".nox",
}

# İçe aktarmaları _ önekiyle yapıyoruz → mevcut dosyalarda isim çakışması olmaz.
HELPER_BLOCK = '''
# --- llama-server / vendor otomatik keşif (patch_llama_server.py) ---
import os as _os
import shutil as _shutil
from pathlib import Path as _Path


def _resolve_llama_server():
    """llama-server binary yolu: env -> PATH -> fallback."""
    for _var in ("MODEL_ENGINE_LLAMA_SERVER", "LLAMA_SERVER_PATH", "LLAMA_SERVER"):
        _val = _os.environ.get(_var)
        if _val and _os.path.isfile(_val) and _os.access(_val, _os.X_OK):
            return _Path(_val)
    _found = _shutil.which("llama-server")
    if _found:
        return _Path(_found)
    return __resolve_llama_server()


def _resolve_llama_dir():
    """llama.cpp dizini: env -> llama-server parent."""
    _val = _os.environ.get("MODEL_ENGINE_LLAMA_DIR")
    if _val:
        return _Path(_val)
    return _resolve_llama_server().parent


def _resolve_llama_vendor():
    """CUDA vendor dizini: env -> fallback."""
    for _var in ("MODEL_ENGINE_CUDA_VENDOR", "LLAMA_CUDA_VENDOR"):
        _val = _os.environ.get(_var)
        if _val:
            return _Path(_val)
    return __resolve_llama_vendor()
# --- /otomatik keşif ---
'''

# SIRA ÖNEMLİ: en özel olan önce. Dosya eşleşince daha kısa desen tetiklenmez.
REPLACEMENTS = [
    # 1) Path.home() / ".../llama-server"
    (
        re.compile(
            r'Path\.home\(\)\s*/\s*'
            r'["\']\.lmstudio/extensions/backends/'
            r'llama\.cpp-linux-x86_64-nvidia-cuda12-avx2-2\.23\.1/llama-server["\']'
        ),
        '_resolve_llama_server()',
        'Path.home() / llama-server',
    ),
    # 2) Path.home() / ".../vendor/linux-llama-cuda12-vendor-v1"
    (
        re.compile(
            r'Path\.home\(\)\s*/\s*'
            r'["\']\.lmstudio/extensions/backends/vendor/'
            r'linux-llama-cuda12-vendor-v1["\']'
        ),
        '_resolve_llama_vendor()',
        'Path.home() / vendor',
    ),
    # 3) String literal: .../llama-server   (tilde veya absolute)
    (
        re.compile(
            r'["\'](?:[^"\'\n]*/)?'
            r'\.lmstudio/extensions/backends/'
            r'llama\.cpp-linux-x86_64-nvidia-cuda12-avx2-2\.23\.1/llama-server["\']'
        ),
        'str(_resolve_llama_server())',
        'str / llama-server',
    ),
    # 4) String literal: .../vendor/linux-llama-cuda12-vendor-v1
    (
        re.compile(
            r'["\'](?:[^"\'\n]*/)?'
            r'\.lmstudio/extensions/backends/vendor/'
            r'linux-llama-cuda12-vendor-v1["\']'
        ),
        'str(_resolve_llama_vendor())',
        'str / vendor',
    ),
    # 5) String literal: .../llama.cpp-...-2.23.1   (dizin, /llama-server YOK)
    (
        re.compile(
            r'["\'](?:[^"\'\n]*/)?'
            r'\.lmstudio/extensions/backends/'
            r'llama\.cpp-linux-x86_64-nvidia-cuda12-avx2-2\.23\.1["\']'
        ),
        'str(_resolve_llama_dir())',
        'str / llama.cpp dir',
    ),
]


def iter_py_files(root: Path):
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        yield path


def find_insert_line(lines):
    """Modül docstring'inden ve son top-level import'tan sonraki index."""
    n = len(lines)
    i = 0
    if i < n and lines[i].startswith("#!"):
        i += 1
    while i < n and not lines[i].strip():
        i += 1
    if i < n and lines[i].lstrip().startswith(('"""', "'''")):
        q = lines[i].lstrip()[:3]
        s = lines[i].lstrip()
        if s.count(q) >= 2 and len(s) > 3:
            i += 1
        else:
            i += 1
            while i < n and q not in lines[i]:
                i += 1
            i += 1

    last_import = i
    j = i
    limit = min(n, i + 250)
    while j < limit:
        s = lines[j].strip()
        if not s or s.startswith("#"):
            j += 1
            continue
        if s.startswith(("import ", "from ")):
            last_import = j + 1
            if "(" in s and ")" not in s:
                k = j + 1
                while k < limit:
                    if ")" in lines[k]:
                        last_import = k + 1
                        j = k
                        break
                    k += 1
            j += 1
            continue
        break
    return last_import


def ensure_helper(text):
    if "def _resolve_llama_server" in text:
        return text
    lines = text.splitlines()
    at = find_insert_line(lines)
    lines.insert(at, HELPER_BLOCK)
    out = "\n".join(lines)
    if text.endswith("\n"):
        out += "\n"
    return out


def process(path, apply, root):
    try:
        original = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None

    new_text = original
    hits = []
    for rx, repl, label in REPLACEMENTS:
        new_text, n = rx.subn(repl, new_text)
        if n:
            hits.append((label, n))

    if not hits:
        return None

    new_text = ensure_helper(new_text)
    rel = path.relative_to(root)
    print(f"\n=== {rel} ===")
    for label, n in hits:
        print(f"  · {label}: {n}")
    for i, line in enumerate(original.splitlines(), 1):
        if any(rx.search(line) for rx, _, _ in REPLACEMENTS):
            print(f"  L{i}: {line.strip()[:160]}")

    if not apply:
        print("  (dry-run — yazılmadı)")
        return hits

    backup = path.with_name(f"{path.name}.bak.{datetime.now():%Y%m%d_%H%M%S}")
    shutil.copy2(path, backup)
    path.write_text(new_text, encoding="utf-8")
    print(f"  [✓] yazıldı (yedek: {backup.name})")
    return hits


def revert_all(root: Path):
    backups = sorted(root.rglob("*.bak.*"))
    if not backups:
        print("Geri alınacak .bak bulunamadı.")
        return
    for bak in backups:
        orig = bak.with_name(bak.name.split(".bak.")[0])
        print(f"  {bak.relative_to(root)} -> {orig.relative_to(root)}")
    if input("Tümü geri alınsın mı? [y/N] ").strip().lower() != "y":
        return
    for bak in backups:
        orig = bak.with_name(bak.name.split(".bak.")[0])
        shutil.copy2(bak, orig)
        print(f"[↺] {orig.relative_to(root)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="değişiklikleri yaz (varsayılan: dry-run)")
    ap.add_argument("--revert", action="store_true",
                    help=".bak dosyalarından geri al")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        sys.exit(f"Proje bulunamadı: {root}")

    if args.revert:
        return revert_all(root)

    total_files = total_hits = 0
    for path in iter_py_files(root):
        result = process(path, args.apply, root)
        if result:
            total_files += 1
            total_hits += sum(n for _, n in result)

    print(f"\nÖzet: {total_files} dosya, {total_hits} eşleşme")
    if not args.apply and total_files:
        print("Uygulamak için:  python3 patch_llama_server.py --apply")


if __name__ == "__main__":
    main()
