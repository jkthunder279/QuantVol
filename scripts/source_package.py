"""Create a shareable research archive, clearing notebook outputs in the copy."""

import hashlib
import json
import time
import zipfile
from pathlib import Path

FILES = """
quantvol/*.py scripts/*.py scripts/*.cjs tests/*.py cpp/*.cpp cpp/CMakeLists.txt
frontend/*.tsx frontend/*.css frontend/package*.json frontend/lessons.json
frontend/tsconfig.json frontend/index.html frontend/*.ts frontend/*.mjs
paper/*.tex paper/QuantVol-research.pdf docs/.nojekyll docs/index.html docs/studies.js docs/later_results.json docs/latency.svg docs/*.md docs/validation_2026.json docs/broad_results.json
configs/research.yaml configs/holdout24.json configs/holdout26.json
configs/refinement.json configs/tuesday24.json configs/later26_plan.json configs/later26.json notebooks/*.ipynb
.github/workflows/test.yml requirements.txt requirements-win-py312.lock pyproject.toml
Dockerfile docker-compose.yml render.yaml .gitignore .dockerignore .env.example
README.md LEARNING_LOG.md PROBLEMS.md RESEARCH.md
""".split()


def package():
    dest = Path("output") / time.strftime(
        "QuantVol-source-%Y%m%dT%H%M%SZ.zip", time.gmtime()
    )
    dest.parent.mkdir(exist_ok=True)
    paths = set()
    for pattern in FILES:
        found = list(Path(".").glob(pattern))
        if not found:
            raise FileNotFoundError(pattern)
        paths.update(found)
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            if path.is_symlink() or not path.resolve().is_relative_to(Path.cwd()):
                raise ValueError(path)
            data = path.read_bytes()
            if path.suffix == ".ipynb":
                nb = json.loads(data)
                for cell in nb["cells"]:
                    if cell["cell_type"] == "code":
                        cell.update(outputs=[], execution_count=None)
                data = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode()
            archive.writestr(path.as_posix(), data)
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError("invalid ZIP")
    print(dest, len(paths), hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
