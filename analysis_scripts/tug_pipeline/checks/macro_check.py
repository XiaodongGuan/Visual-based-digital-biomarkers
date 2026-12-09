"""Cross-check the number macros: used in the input tex files but undefined, and defined but unused.

Usage: python macro_check.py [--input-only]   (run from anywhere; exits 1 if any used macro is undefined)
       python macro_check.py --root <project dir> [--extra supplementary.tex]
           checks another LaTeX project with the same layout (main.tex, sections/, tables/numbers.tex), for example
           manuscript_v1011/manuscript_tex_npj (2026-10-12); --extra adds a stand-alone file of that project
"""
import os
import re
import sys

M = "/path/to/project/XG_hotasTUG/manuscript_tex"
if "--root" in sys.argv:
    M = os.path.abspath(sys.argv[sys.argv.index("--root") + 1])
NUMBERS = sys.argv[sys.argv.index("--numbers") + 1] if "--numbers" in sys.argv else "numbers.tex"   # e.g. --numbers numbers_imu.tex
defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", open(os.path.join(M, "tables", NUMBERS)).read()))
main = open(os.path.join(M, "main.tex")).read()
inputs = re.findall(r"\\input\{sections/(\w+)\}", main)
own = {"todo", "tug", "input", "ref", "cite", "citep", "citet", "citealp", "label", "textbf", "emph", "textit"}
used = {}
files = [(name, os.path.join(M, "sections", f"{name}.tex")) for name in inputs]
if "--extra" in sys.argv:
    extra = sys.argv[sys.argv.index("--extra") + 1]
    files.append((extra, os.path.join(M, extra)))
    inputs.append(extra)
for name, path in files:
    tex = open(path).read()
    tex = re.sub(r"(?<!\\)%.*", "", tex)                       # strip comments
    for m in re.findall(r"\\([A-Za-z]+)", tex):
        used.setdefault(m, set()).add(name)
candidates = {m for m in used if m in defined or (m[0].islower() and m not in own and len(m) > 4 and re.search(r"[A-Z]", m))}
undefined = sorted(m for m in candidates if m not in defined)
unused = sorted(m for m in defined if m not in used)
print(f"input files: {inputs}")
print(f"defined: {len(defined)}, used-and-defined: {len(candidates) - len(undefined)}, unused: {len(unused)}")
if undefined:
    print("USED BUT UNDEFINED:")
    for m in undefined:
        print(f"  \\{m}  in {sorted(used[m])}")
if "--unused" in sys.argv:
    print("defined but unused:", ", ".join(unused))
sys.exit(1 if undefined else 0)
