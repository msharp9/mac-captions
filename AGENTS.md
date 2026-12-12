# Agent instructions

mac-captions: Automatically display captions and subtitles at the bottom of your mac

## Conventions

- **Work in a git worktree on its own branch** and open a PR for every change. Other sessions may share
  this checkout. Put worktrees in `.worktrees/<branch>` inside this repo (it's gitignored), never beside
  it or anywhere else.
- **No comments in code.** Names and structure carry the meaning. A comment is only for something the
  code can't say, such as a workaround for an upstream bug, and has to justify itself.
- **Docstrings are documentation, not comments**: write them for Sphinx autodoc, with doctest examples
  (`uv run pytest --doctest-modules src`).
- **Tests run in parallel** (pytest-xdist), so keep each one independent and write files under
  `tmp_path`, never into the checkout. `uv run pytest -n 0` runs them serially, e.g. with `--pdb`.
- **Pin third-party code by commit SHA** with the version in a trailing comment; update prek revs with
  `uvx prek autoupdate --freeze`.
- **Keep notes in the issue tracker, not docs.** Docs are for users.
- **Record decisions that are expensive to reverse as ADRs** in `docs/decisions/` with the `write-adr`
  skill from [msharp9/sharp-skills](https://github.com/msharp9/sharp-skills).
- **Every PR gets an independent review** before merge, with the `review-pr` skill from
  [msharp9/sharp-skills](https://github.com/msharp9/sharp-skills).
<<<<<<< before updating

## Commands

```bash
uv sync                  # install
uv run pytest            # tests + coverage
uv run ruff check        # lint
uv run ruff format       # format
```

The runtime environment (PyTorch, MLX, audio libraries) is managed by pixi: `pixi install`, `pixi run test`,
`pixi run captions`. The Swift package (`Package.swift`, `Sources/`) is built separately.
=======
>>>>>>> after updating
