import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).parents[2]
PACKAGES = ["anndata", "h5py", "numpy", "scikit-learn", "timm", "torch", "transformers"]


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def write_manifest(
    out_dir: Path, experiment_name: str, config: dict, seed: int
) -> None:
    """Record what produced the files in out_dir."""
    # Only files that can change a result; graphify output is noise here.
    changes = _git("status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock")
    manifest = {
        "experiment_name": experiment_name,
        "config": config,
        "seed": seed,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(changes),
        "python_version": platform.python_version(),
        "package_versions": {p: version(p) for p in PACKAGES},
        "timestamp": datetime.now(UTC).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
