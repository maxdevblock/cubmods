# Drafts (not published)

This folder is outside `docs/source`, so Read the Docs does not build it.
It holds the documentation of the CUBSH2 family, to be published together
with the CUBSH2 paper.

| File | Destination at publication |
|---|---|
| `manual_cubsh2.rst` | `docs/source/manual.rst`: the "CUBSH2 family" section just before "CUSH family"; the MULTICUB part at the end of the MULTICUB section |
| `cubmods_rst_snippet.rst` | `docs/source/cubmods.rst`, between the `cubsh` and `cubsh_ywx` modules |
| `img/*.png` | `docs/source/img/` |

## Checklist at publication

1. Rename the modules without the leading underscore
   (`git mv cubmods/_cubsh2.py cubmods/cubsh2.py`,
   `git mv cubmods/_cubsh2_ywxu.py cubmods/cubsh2_ywxu.py`)
   and replace `_cubsh2` with `cubsh2` in `cubmods/gem.py` and
   `cubmods/cubsh2_ywxu.py` (`grep -rn "_cubsh2" cubmods tests`).
2. Add the entries of `cubmods_rst_snippet.rst` to `docs/source/cubmods.rst`.
3. In `docs/source/manual.rst`, change "six families" into "seven families",
   add `- CUBSH2 (CUB + 2 SHelter choices)` after CUBSH, and insert the sections
   of `manual_cubsh2.rst`, adding the references of the paper.
4. Document CUBSH2 in the docstrings marked `TODO(publication)`
   (`grep -rn "TODO(publication)" cubmods`).
5. Optionally append `tests/multicubsh2.py` to `tests/test_multicub.py`,
   so that the manual and the tests keep matching.
6. Delete this folder.
