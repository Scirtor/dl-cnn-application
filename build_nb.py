"""Turn nb_src/*.py (cells split by '#%%') into notebooks. Usage: build_nb.py 01_urls_baseline ..."""
import sys, re, nbformat as nbf
for n in sys.argv[1:]:
    src = open(f"nb_src/{n}.py").read(); nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for part in re.split(r"^#%%", src, flags=re.M)[1:]:
        md = part.startswith(" md"); body = part.split("\n", 1)[1].strip()
        nb.cells.append((nbf.v4.new_markdown_cell if md else nbf.v4.new_code_cell)(body))
    for i, c in enumerate(nb.cells): c["id"] = f"c{i}"
    nbf.write(nb, n + ".ipynb")
