"""Path helpers for resolving project paths and formatting POSIX paths."""

from pathlib import Path

# GATEWAY root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def resolve_path(path_input: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve a path against base_dir if it is relative."""
    p = Path(path_input)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def to_portable_path(path_input: str | Path, base_dir: Path = PROJECT_ROOT) -> str:
    """Return a POSIX path relative to base_dir when possible."""
    p = Path(path_input).resolve()
    try:
        return p.relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return p.as_posix()
