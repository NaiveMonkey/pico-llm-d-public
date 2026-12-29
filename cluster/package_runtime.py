"""Build a private deployment archive from the working tree, including untracked sources."""

import hashlib
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def sources():
    yield from map(
        Path,
        [
            ".python-version",
            "pyproject.toml",
            "uv.lock",
            "configs/local-fake-pd.json",
            "configs/local-metal.json",
            "src/pico_llm_d/local-metal.json",
            "cluster/nvidia/env.example",
            "cluster/README.md",
            "cluster/experiments.md",
            "cluster/stages.md",
        ],
    )
    for folder in ("src/pico_llm_d", "benchmarks", "cluster/nvidia"):
        for file in sorted((ROOT / folder).rglob("*.py")):
            yield file.relative_to(ROOT)
    for file in sorted((ROOT / "cluster/nvidia").glob("*.sh")):
        yield file.relative_to(ROOT)


def scrub(info):
    if not info.isfile():
        raise ValueError(f"Unexpected archive entry {info.name}")
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    info.pax_headers = {}
    return info


def main():
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        archive = Path(tmp) / "gpu-runtime.tar.gz"
        with tarfile.open(archive, "w:gz", dereference=True) as bundle:
            for name in sources():
                source = ROOT / name
                if not source.resolve().is_relative_to(ROOT) or not source.is_file():
                    raise ValueError(f"Invalid runtime source {name}")
                bundle.add(source, arcname=str(name), recursive=False, filter=scrub)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        checksum = archive.with_suffix(".gz.sha256")
        checksum.write_text(f"{digest}  {archive.name}\n")
        archive.replace(out / archive.name)
        checksum.replace(out / checksum.name)
    print(out / archive.name, digest)


if __name__ == "__main__":
    main()
