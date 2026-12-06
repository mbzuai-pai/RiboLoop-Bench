"""Fetching the upstream checkout, and checks against the fetched one (``riboloop-bench folding fetch``)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from riboloop_bench.folding import cli
from riboloop_bench.folding.upstream import (
    PATCH_DIR,
    UPSTREAM_COMMIT,
    UpstreamError,
    UpstreamNotFoundError,
    fetch_upstream,
)

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


def _git(*args: str | Path) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@t", *map(str, args)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str, Path]:
    """A one-commit repository standing in for upstream, and a folder with one patch against it."""
    repository = tmp_path / "origin"
    (repository / "src").mkdir(parents=True)
    (repository / "src" / "train_model.py").write_text("seed = 0\n")
    _git("init", "-q", repository)
    _git("-C", repository, "add", ".")
    _git("-C", repository, "commit", "-q", "-m", "release")
    (repository / "src" / "train_model.py").write_text("seed = 42\n")
    patches = tmp_path / "patches"
    patches.mkdir()
    (patches / "0001-seed.patch").write_text(_git("-C", repository, "diff") + "\n")
    _git("-C", repository, "checkout", "-q", "--", ".")
    return repository, _git("-C", repository, "rev-parse", "HEAD"), patches


@needs_git
def test_fetch_clones_patches_and_is_idempotent(origin: tuple[Path, str, Path], tmp_path: Path) -> None:
    url, commit, patches = origin
    destination = tmp_path / "vendor" / "upstream"
    with pytest.raises(UpstreamNotFoundError, match="run without --verify"):
        fetch_upstream(destination, verify=True, url=str(url), commit=commit, patch_dir=patches)
    fetch_upstream(destination, url=str(url), commit=commit, patch_dir=patches)
    assert (destination / "src" / "train_model.py").read_text() == "seed = 42\n"
    fetch_upstream(destination, url=str(url), commit=commit, patch_dir=patches)  # already applied: skipped
    fetch_upstream(destination, verify=True, commit=commit, patch_dir=patches)
    assert (destination / "src" / "train_model.py").read_text() == "seed = 42\n"


@needs_git
def test_fetch_refuses_another_commit_or_conflicting_changes(origin: tuple[Path, str, Path], tmp_path: Path) -> None:
    url, commit, patches = origin
    destination = tmp_path / "upstream"
    fetch_upstream(destination, url=str(url), commit=commit, patch_dir=patches)
    _git("-C", destination, "checkout", "-q", "--", ".")
    _git("-C", destination, "commit", "-q", "--allow-empty", "-m", "local")
    with pytest.raises(UpstreamError, match="expected"):
        fetch_upstream(destination, commit=commit, patch_dir=patches)
    _git("-C", destination, "checkout", "-q", "--detach", commit)
    (destination / "src" / "train_model.py").write_text("seed = 7\n")
    with pytest.raises(UpstreamError, match="neither applies"):
        fetch_upstream(destination, commit=commit, patch_dir=patches)
    _git("-C", destination, "checkout", "-q", "--", ".")
    with pytest.raises(UpstreamError, match="not applied"):
        fetch_upstream(destination, verify=True, commit=commit, patch_dir=patches)


def test_fetch_command_reports_a_missing_checkout(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="does not exist"):
        cli.main(["fetch", "--verify", "--upstream", str(tmp_path / "missing")])


def test_patches_only_touch_files_we_modified() -> None:
    touched = set()
    for patch in sorted(PATCH_DIR.glob("*.patch")):
        touched |= {line.split(" b/")[-1] for line in patch.read_text().splitlines() if line.startswith("diff --git")}
    expected = {"src/train_model.py", "src/test_model.py"}
    assert touched == expected


@pytest.mark.upstream
def test_checkout_is_pinned_and_patched(folding_upstream: Path) -> None:
    if not (folding_upstream / ".git").exists():
        pytest.skip("upstream is not a git checkout")
    assert fetch_upstream(folding_upstream, verify=True) == folding_upstream
    assert _git("-C", folding_upstream, "rev-parse", "HEAD") == UPSTREAM_COMMIT


@pytest.mark.upstream
def test_patched_scripts_take_seed_and_require_gpu(folding_upstream: Path) -> None:
    for script in ("train_model.py", "test_model.py"):
        source = (folding_upstream / "src" / script).read_text()
        assert '"--seed", default=42' in source
        assert '"--require_gpu"' in source


@pytest.mark.upstream
@pytest.mark.parametrize("width", [1280, 2048])
def test_upstream_predictor_accepts_our_embedding_widths(folding_upstream: Path, width: int) -> None:
    # A subprocess keeps upstream's bare module names (model, utils, ...) out of this session.
    code = (
        "import sys, torch\n"
        f"sys.path.insert(0, {str(folding_upstream / 'src')!r})\n"
        "from model import SecondaryStructurePredictor\n"
        f"net = SecondaryStructurePredictor(embed_dim={width}, device='cpu', lr=1e-4)\n"
        f"out = net(torch.randn(2, 17, {width}))\n"
        "assert tuple(out.shape) == (2, 17, 17), out.shape\n"
        "assert torch.allclose(out, out.transpose(-1, -2))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
