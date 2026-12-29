# AGENTS.md

Keep this file short — it is loaded into agent context.

## Dependency pins

Always pin dependencies in `pyproject.toml` with three-component compatible-release constraints (e.g. `pydantic~=2.14.2`), never bare `>=` or two-component pins.

## Docker images

Always pin docker images in `docker-compose.yml` to a specific version tag, never `latest`.

## Errors

Errors raised in the `tech_market_researcher` main logic should be subclasses of `BaseTechMarketResearcherError` (`core/errors.py`).

## Architecture diagrams

The diagrams live in `documentation/design.md` (linked from the README). The main architecture diagram does not include the bootstrap script itself; the separate `Bootstrapping` diagram covers the services it provisions. Node names should stay consistent between the diagrams. Remind the user to update them whenever the implementation changes and a diagram no longer matches.

## Documentation

Write prose in short, focused paragraphs: one topic per paragraph, with related information grouped together. For dense content — several parallel facts or sub-items under one topic — break it into bullet points instead of a long paragraph.

After completing a change, check the README and documentation/design.md for statements that are now outdated or missing a newly user-visible behavior, and remind the user of anything that needs updating.

If a folder contains a README, read it before editing files in that folder.

## Logging

Add log statements to new functionality so agent runs can be diagnosed from the logs. Log operations (what the agent is doing), not personal or content data: never log user messages, search queries, URLs, or fetched/indexed content.

## Tests

Do not write new tests unless explicitly instructed to. Modifying or extending existing tests is allowed, but only by following an already established test pattern. Do not introduce new types of tests.

The evals double as the project's end-to-end tests. New functionality should come with new benchmark eval records that exercise it.

## Git

Do not stage, unstage, or commit files, unless explicitly instructed. The user might stage files as they review your work.

## Pre-commit hooks

Do not run pre-commit checks proactively or after every change. Run them before the user commits, for example when they ask for a commit message or otherwise signal they are about to commit. When running them, delegate a `pre-commit run --all-files` run to a sub-agent, so the output does not clutter the main conversation. If explicitly asked to commit, no need to run hooks separately — they will run automatically during the commit.

## Evals naming

Common evals and the MLflow evals use "record" for a dataset entry; the Phoenix evals use "example" (Phoenix's API word for the same thing) unless a name is constrained by the common code, e.g. `record_filters`.

## Parameter units

Name parameters and config fields with their unit baked in, e.g. `_seconds`, `_per_second` or `_mb`.

## Reusable strings

Put reusable string values (provider kinds, roles, config keys) as constants in the module's `constants.py` instead of repeating literals.

## Docstrings

Short and to the point. Describe what the function does without repeating its name. Document `Args:`/`Returns:` only when something important needs to be stated (units, invariants, side effects, edge cases); otherwise omit them.
