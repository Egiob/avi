"""Paths for files stored in the repository."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_ROOT = REPO_ROOT / "config"
MODEL_ROOT = REPO_ROOT / "models"
CHECKPOINT_ROOT = REPO_ROOT / "ckpts"


def resolve_repo_path(path):
    """Resolve a repository-relative path while preserving absolute paths."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


__all__ = ["CHECKPOINT_ROOT", "CONFIG_ROOT", "DATA_ROOT", "MODEL_ROOT", "REPO_ROOT", "resolve_repo_path"]
