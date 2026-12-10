# Agent instructions

mac-captions: Automatically display captions and subtitles at the bottom of your mac

## Conventions

- **Pin third-party code by commit SHA**, with the version in a trailing comment: GitHub Actions `uses:`
  and prek `rev`. A tag can be moved to point at different code; a SHA can't. zizmor enforces
  this for workflows. Dependabot updates the workflow pins; update hook revs with
  `uvx prek autoupdate --freeze`.
- **Work in a git worktree on its own branch** and open a PR for every change. Other sessions may share
  this checkout. Put worktrees in `.worktrees/<branch>` inside this repo (it's gitignored), never beside
  it or anywhere else.
- **No comments in code.** Names and structure carry the meaning. A comment is only for something the
  code can't say, such as a workaround for an upstream bug, and has to justify itself.
- **Docstrings are documentation, not comments.** Give public modules, classes and functions
  docstrings that Sphinx autodoc can render (reStructuredText fields such as `:param:` and
  `:returns:`), with examples written as doctests (`>>>`). The tests don't collect them by default;
  check them with `uv run pytest --doctest-modules src`. Keep them accurate: they're part of the code.
- **Keep notes in the issue tracker, not docs.** Docs are for users:
  short and succinct.
- **Record decisions that are expensive to reverse as ADRs** in `docs/decisions/` with the `write-adr`
  skill from [msharp9/sharp-skills](https://github.com/msharp9/sharp-skills).
- **Test coverage stays at 95% or above.** `uv run pytest` fails below it (`fail_under` in
  `pyproject.toml`).
- **Everything is linted and formatted.** The hooks in `prek.toml` are the source of
  truth: run `uvx prek run --all-files`; CI runs the same hooks, and also scans the whole git
  history with gitleaks, since the commit hook only sees staged changes.
- **Every PR gets an independent review** before merge, with the `review-pr` skill from
  [msharp9/sharp-skills](https://github.com/msharp9/sharp-skills).

## Commands

```bash
uv sync                  # install
uv run pytest            # tests + coverage
uv run ruff check        # lint
uv run ruff format       # format
```

The runtime environment (PyTorch, MLX, audio libraries) is managed by pixi: `pixi install`, `pixi run test`,
`pixi run captions`. The Swift package (`Package.swift`, `Sources/`) is built separately.
