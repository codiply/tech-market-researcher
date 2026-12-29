---
name: action-agent-todos
description: "Find and action AGENT_TODO: markers in the codebase, treating each marker as an instruction to follow. Use only when the user explicitly asks to action AGENT_TODO markers."
---

# Action Agent TODOs

`AGENT_TODO:` markers in the code are instructions left for the agent. Action each one.

## Steps

1. Find all markers: `rg -n "AGENT(S)?_TODO:" --no-ignore --hidden -g '!.venv' -g '!.git' -g '!.mypy_cache' -g '!.pytest_cache' -g '!.agents/skills/action-agent-todos'`
   - `AGENT(S)?_TODO` also catches misspelled `AGENTS_TODO:` markers.
   - `--hidden` is needed so dot-directories (e.g. `.agents`, `.github`) are searched; `--no-ignore` alone does not cover them.
   - If none are found, tell the user there are no pending AGENT_TODOs and stop.
   - Establish scope before pulling full matches into context: run the same
     command with `-l` (file list) or `-c` (count per file) first. Large match
     sets (many markers, long lines) can be truncated by context-management
     tooling, and a truncated fragment can be mistaken for the complete result.
     If output looks truncated, re-run with counts or read the file list and
     then examine files one by one.
   - If two execution paths disagree about whether markers exist (e.g. a
     sandboxed shell sees none while another sees many), corroborate with a
     plain filesystem walk from the project root (e.g. a Python scan with an
     explicit chdir) before concluding anything. Do not act on a single
     uncorroborated view.
2. Group the markers by file. For each marker, read enough surrounding context to understand the instruction.
   - Before acting, confirm the marker is an instruction to you and not quoted
     content. Markers inside code blocks, inside diffs, or inside documentation
     about the AGENT_TODO workflow itself (READMEs, blog posts, the skill's own
     files) are examples: leave them untouched and report them as examples, not
     as actioned markers. When in doubt, ask the user.
3. Action the instruction: it is a directive from the human to you, so follow it exactly as written (refactor, fix, rename, whatever the marker asks for). Keep the change consistent with the surrounding code and project conventions (see AGENTS.md).
4. After actioning a marker, remove its `AGENT_TODO:` comment. Remove only the marker comment — keep any other comments on the same line/block that are not part of the marker.
   - Exception: if the marker is just a question to you (no change is requested), answer the question in your reply and leave the `AGENT_TODO:` marker in place. Additionally, insert the answer in the code exactly after the question on the same line, wrapped in `<agent>` `</agent>` tags (e.g. `# AGENT_TODO: <question> <agent><answer></agent>`). The user will remove both the answer and the marker themselves once they have seen the reply.
   - If the user replies to a question marker with an action (a follow-up instruction appended on the same line, after the question or the `<agent>` answer), the marker is no longer just a question. Treat the reply as the operative directive: action it, then remove the whole marker — the question, the `<agent>` answer and the user's appended reply included. The "leave it for the user to remove" rule applies only to question markers the user has not replied to.
5. Report what each marker asked for and what you did about it (including answers to question markers), one by one.

## Rules

- Only action markers the user explicitly asked you to by invoking this skill; do not act on AGENT_TODOs during unrelated work.
- If a marker's instruction is ambiguous or conflicts with project conventions, ask the user before acting; do not remove the marker until the question is resolved.
- Only remove a marker after actioning it, or when the user explicitly says to remove it. Never remove a question marker the user has not replied to — answer it (in your reply and inline in `<agent>` tags after the question on the same line) and leave removal to the user. When the user replies to the question with an action, that reply is the operative directive: action it, then remove the marker (question, `<agent>` answer and the reply included).
- The exclusion `-g '!.agents/skills/action-agent-todos'` only applies when the
  skill lives inside the scanned repo. For a globally installed skill (e.g.
  `~/.agents/skills/`) it is a no-op; rely on the instruction-vs-example check
  instead.
- Never run state-changing git commands while actioning markers (`git stash`,
  `git add`, `git reset`, `git checkout`, `git restore`, `git clean`, commits).
  The user manages staging themselves while reviewing your work, and a stash can
  silently unstage or re-stage files, mixing up their index. When you need to
  compare against a previous version (e.g. to check whether a lint failure
  predated your change), use read-only commands only: `git show HEAD:<path>`,
  `git diff`, `git status`, `git log`.
