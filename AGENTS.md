# Workspace Workflow Rules

## Pull Requests After Major Changes

- After completing each major change (new feature, security or scale improvement, architectural refactor, or multi-file workflow update):
  1. Run the relevant backend/frontend linters and test suites (`ruff check app tests`, `ruff format --check app tests`, `pytest`, `npm --prefix frontend run build`, and `npm --prefix frontend run test:e2e` as applicable).
  2. Commit changes on a feature branch (never push directly to `main` without a PR) and push the branch to `origin`.
  3. Open a GitHub Pull Request targeting `main` via GitHub CLI (`gh pr create`; on Windows use `& "C:\Program Files\GitHub CLI\gh.exe"` if `gh` is not on `PATH`). Include a concise summary of changes and observed test verification results in the PR description.

## Automated PR Fixes

- [autofix.yml](.github/workflows/autofix.yml) automatically runs `ruff check --fix`, `ruff format`, and `cargo fmt` on same-repo pull requests (`opened`, `synchronize`, `reopened`) and commits fixes back to the PR branch.
- Still run `ruff` formatting and linting locally before pushing so PR commits start clean.
