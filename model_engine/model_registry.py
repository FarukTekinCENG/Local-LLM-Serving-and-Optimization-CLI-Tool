from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bootstrap import ROOT
from .settings import MODEL_CATALOG_FILE, load_json


def default_model_cache_dir() -> Path:
    explicit = os.environ.get("MODEL_ENGINE_MODEL_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "model-engine" / "models"
    return Path.home() / ".cache" / "model-engine" / "models"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    aliases: List[str]
    backend: str
    hf_repo: Optional[str]
    hf_file: Optional[str]
    default_runtime_profile: Optional[str]
    default_context_length: Optional[int]
    local_paths: List[str]

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ModelSpec":
        return cls(
            name=str(raw["name"]),
            aliases=[str(item) for item in raw.get("aliases", [])],
            backend=str(raw.get("backend", "llama_server")),
            hf_repo=raw.get("hf_repo"),
            hf_file=raw.get("hf_file"),
            default_runtime_profile=raw.get("default_runtime_profile"),
            default_context_length=raw.get("default_context_length"),
            local_paths=[str(item) for item in raw.get("local_paths", [])],
        )


@dataclass(frozen=True)
class ResolvedModel:
    requested: str
    model_id: str
    model_path: str
    backend: Optional[str]
    source: str
    spec: Optional[ModelSpec] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "requested": self.requested,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "backend": self.backend,
            "source": self.source,
        }
        if self.spec is not None:
            payload["catalog"] = {
                "name": self.spec.name,
                "hf_repo": self.spec.hf_repo,
                "hf_file": self.spec.hf_file,
                "default_runtime_profile": self.spec.default_runtime_profile,
                "default_context_length": self.spec.default_context_length,
            }
        return payload


def load_model_catalog() -> Dict[str, ModelSpec]:
    data = load_json(MODEL_CATALOG_FILE)
    catalog: Dict[str, ModelSpec] = {}
    for raw in data.get("models", []):
        spec = ModelSpec.from_dict(raw)
        for key in [spec.name, *spec.aliases]:
            catalog[_normalise_model_key(key)] = spec
    return catalog


def lookup_model_spec(model: str) -> Optional[ModelSpec]:
    return load_model_catalog().get(_normalise_model_key(model))


def resolve_model(
    model: str,
    *,
    auto_install: bool = False,
    cache_dir: Optional[Path] = None,
    hf_repo: Optional[str] = None,
    hf_file: Optional[str] = None,
) -> ResolvedModel:
    direct = _resolve_direct_path(model)
    if direct is not None:
        return ResolvedModel(
            requested=model,
            model_id=_model_id_from_path(direct),
            model_path=str(direct),
            backend="llama_server" if direct.suffix == ".gguf" else None,
            source="path",
        )

    spec = lookup_model_spec(model)
    if spec is not None:
        local_path = _first_existing_path(spec.local_paths)
        if local_path is not None:
            return ResolvedModel(
                requested=model,
                model_id=spec.name,
                model_path=str(local_path),
                backend=spec.backend,
                source="catalog-local",
                spec=spec,
            )
        cached = _cached_catalog_path(spec, cache_dir)
        if cached.exists():
            return ResolvedModel(
                requested=model,
                model_id=spec.name,
                model_path=str(cached),
                backend=spec.backend,
                source="catalog-cache",
                spec=spec,
            )
        if auto_install:
            installed = install_model(model, cache_dir=cache_dir)
            return installed
        raise FileNotFoundError(_missing_catalog_message(spec))

    if hf_repo or _looks_like_hf_gguf_ref(model):
        repo_id, filename = _hf_ref_parts(model, hf_repo=hf_repo, hf_file=hf_file)
        if not filename:
            raise ValueError("A GGUF Hugging Face model needs --hf-file or repo/file.gguf syntax.")
        cached = _cached_hf_path(repo_id, filename, cache_dir)
        if cached.exists():
            return ResolvedModel(
                requested=model,
                model_id=_model_id_from_hf(repo_id, filename),
                model_path=str(cached),
                backend="llama_server",
                source="hf-cache",
            )
        if auto_install:
            return install_hf_gguf(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
        raise FileNotFoundError(
            f"Model is not installed: {model}. Run install with --hf-repo {repo_id} --hf-file {filename}."
        )

    return ResolvedModel(
        requested=model,
        model_id=model,
        model_path=model,
        backend=None,
        source="raw",
    )


def install_model(model: str, *, cache_dir: Optional[Path] = None) -> ResolvedModel:
    spec = lookup_model_spec(model)
    if spec is None:
        if _looks_like_hf_gguf_ref(model):
            repo_id, filename = _hf_ref_parts(model)
            if not filename:
                raise ValueError("A GGUF Hugging Face model needs repo/file.gguf syntax.")
            return install_hf_gguf(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
        raise KeyError(f"Unknown installable model: {model}")

    local_path = _first_existing_path(spec.local_paths)
    if local_path is not None:
        return ResolvedModel(
            requested=model,
            model_id=spec.name,
            model_path=str(local_path),
            backend=spec.backend,
            source="catalog-local",
            spec=spec,
        )
    if not spec.hf_repo or not spec.hf_file:
        raise RuntimeError(f"Catalog model has no download source: {spec.name}")
    path = _download_hf_file(
        repo_id=spec.hf_repo,
        filename=spec.hf_file,
        target_dir=_catalog_model_dir(spec, cache_dir),
    )
    return ResolvedModel(
        requested=model,
        model_id=spec.name,
        model_path=str(path),
        backend=spec.backend,
        source="catalog-download",
        spec=spec,
    )


def install_hf_gguf(repo_id: str, filename: str, *, cache_dir: Optional[Path] = None) -> ResolvedModel:
    path = _download_hf_file(repo_id=repo_id, filename=filename, target_dir=_hf_model_dir(repo_id, cache_dir))
    return ResolvedModel(
        requested=f"{repo_id}/{filename}",
        model_id=_model_id_from_hf(repo_id, filename),
        model_path=str(path),
        backend="llama_server",
        source="hf-download",
    )


def _download_hf_file(repo_id: str, filename: str, target_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Downloading requires huggingface_hub. Install it with: "
            "python3 -m pip install huggingface_hub"
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    return Path(path).expanduser()


def default_runtime_profile_for(model: str) -> Optional[str]:
    spec = lookup_model_spec(model)
    return spec.default_runtime_profile if spec else None


def default_context_length_for(model: str) -> Optional[int]:
    spec = lookup_model_spec(model)
    return spec.default_context_length if spec else None


def make_openai_config(
    *,
    model_id: str,
    api_base: str,
    context_length: int,
    api_key: str = "local-direct",
) -> str:
    api_base = _api_base_with_v1(api_base)
    return f"""name: Local Direct CUDA Config
version: 1.0.0
schema: v1
models:
  - name: Model Engine Direct CUDA
    provider: openai
    model: {model_id}
    apiBase: {api_base}
    apiKey: {api_key}
    roles:
      - chat
      - edit
      - apply
    capabilities: []
    defaultCompletionOptions:
      contextLength: {context_length}
      maxTokens: 1536
      temperature: 0.1
      topP: 0.9
      stream: true
    chatOptions:
      toolOverrides:
        edit_existing_file:
          disabled: true
        multi_edit:
          disabled: true
        create_new_file:
          disabled: true
  - name: Model Engine Direct CUDA Autocomplete
    provider: openai
    model: {model_id}
    apiBase: {api_base}
    apiKey: {api_key}
    roles:
      - autocomplete
    defaultCompletionOptions:
      contextLength: 4096
      maxTokens: 128
      temperature: 0.05
      topP: 0.9
"""


def _normalise_model_key(value: str) -> str:
    return value.lower().strip()


def _resolve_direct_path(model: str) -> Optional[Path]:
    if model.startswith("file://"):
        model = model[len("file://") :]
    path = Path(model).expanduser()
    if path.exists():
        return path.resolve()
    if path.suffix == ".gguf" and path.is_absolute():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    return None


def _first_existing_path(paths: List[str]) -> Optional[Path]:
    for raw in paths:
        path = Path(os.path.expandvars(raw)).expanduser()
        if path.exists():
            return path.resolve()
    return None


def _catalog_model_dir(spec: ModelSpec, cache_dir: Optional[Path]) -> Path:
    return _cache_root(cache_dir) / spec.name


def _cached_catalog_path(spec: ModelSpec, cache_dir: Optional[Path]) -> Path:
    if spec.hf_file:
        return _catalog_model_dir(spec, cache_dir) / spec.hf_file
    return _catalog_model_dir(spec, cache_dir)


def _hf_model_dir(repo_id: str, cache_dir: Optional[Path]) -> Path:
    return _cache_root(cache_dir) / _safe_path_part(repo_id)


def _cached_hf_path(repo_id: str, filename: str, cache_dir: Optional[Path]) -> Path:
    return _hf_model_dir(repo_id, cache_dir) / filename


def _cache_root(cache_dir: Optional[Path]) -> Path:
    root = Path(cache_dir).expanduser() if cache_dir is not None else default_model_cache_dir()
    try:
        resolved_root = root.resolve()
        resolved_repo = ROOT.resolve()
        if resolved_root == resolved_repo or resolved_repo in resolved_root.parents:
            raise ValueError(
                "Model cache cannot be inside the project directory. "
                "Use MODEL_ENGINE_MODEL_CACHE or --cache-dir outside the repo."
            )
    except FileNotFoundError:
        pass
    return root


def _safe_path_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", value).strip("_")


def _missing_catalog_message(spec: ModelSpec) -> str:
    locations = "\n".join(f"  - {path}" for path in spec.local_paths)
    return (
        f"Model is not installed: {spec.name}\n"
        f"Checked:\n{locations}\n"
        f"Run: model-engine install --model {spec.name}"
    )


def _looks_like_hf_gguf_ref(model: str) -> bool:
    return "/" in model and model.lower().endswith(".gguf")


def _hf_ref_parts(
    model: str,
    *,
    hf_repo: Optional[str] = None,
    hf_file: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    if hf_repo:
        return hf_repo, hf_file
    parts = model.split("/")
    if len(parts) < 3:
        return model, hf_file
    repo_id = "/".join(parts[:2])
    filename = "/".join(parts[2:])
    return repo_id, filename


def _model_id_from_path(path: Path) -> str:
    return path.stem


def _model_id_from_hf(repo_id: str, filename: str) -> str:
    if filename.lower().endswith(".gguf"):
        return Path(filename).stem
    return repo_id.rsplit("/", 1)[-1]


def _api_base_with_v1(api_base: str) -> str:
    trimmed = api_base.rstrip("/")
    if not trimmed.endswith("/v1"):
        trimmed = f"{trimmed}/v1"
    return f"{trimmed}/"
