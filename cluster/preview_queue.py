"""Run the repository queue notebook on selected private windows without publishing data."""

import argparse
import json
import os
import runpy
import shutil
import tempfile
from contextlib import chdir
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path, nargs="+")
    args = parser.parse_args()
    notebook = ROOT / "notebook/queue.ipynb"
    os.environ["MPLBACKEND"] = "Agg"
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "plots").mkdir()
        paths = [p.resolve() for p in args.windows]
        for source in paths:
            if source.parent != (ROOT / "artifacts").resolve():
                parser.error("Select run directories directly under artifacts/")
            target = work / "metrics" / source.name
            target.mkdir(parents=True)
            for name in ("series.csv", "turns.jsonl", "window.json"):
                if name == "series.csv" or (source / name).exists():
                    shutil.copyfile(source / name, target / name)
        script = work / "queue.py"
        script.write_text(
            "\n\n".join(
                "".join(cell["source"])
                for cell in json.loads(notebook.read_text())["cells"]
                if cell["cell_type"] == "code"
            )
        )
        with chdir(work):
            runpy.run_path(str(script))
        for source in paths:
            figure = work / "plots" / (source.name + ".png")
            output = source / "queue-preview.png"
            shutil.copyfile(figure, output)
            print(output)


if __name__ == "__main__":
    main()
