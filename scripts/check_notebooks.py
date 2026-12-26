"""Execute each notebook in a fresh kernel. Keep local data outputs out of source control."""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path("reports/executed")
root.mkdir(parents=True, exist_ok=True)
os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
for path in sorted(Path("notebooks").glob("*.ipynb")):
    if sys.argv[1:] and path.name[:2] not in sys.argv[1:]:
        continue
    nb = nbformat.read(path, 4)
    nbformat.validate(nb)
    print(path, flush=True)
    NotebookClient(nb, timeout=180, kernel_name="python3").execute()
    nbformat.write(nb, root / path.name)
