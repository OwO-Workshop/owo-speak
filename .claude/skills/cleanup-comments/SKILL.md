---
name: cleanup-comments
description: "Comment cleanup: sort and act on every code comment in a scope, then update every docstring in it. Use at a ticket runbook's comment cleanup step, or when asked to clean up or ban code comments."
---

# Cleanup comments

**The scope** is the path or code the arguments name. With no arguments, it's every file the current ticket's PR touched: `gh pr diff <pr> --name-only`, merged or not. With no ticket, ask the user for a scope.

## 1. Sort and act on every comment

Step 3 owns docstrings. A comment a tool reads (a shebang, lint directive or licence header) stays, uncounted and unlinted. Put every other comment in one category, and take its action:

- **Tautology**: repeats what the code shows. Delete it.
- **Stale**: off the Keep list, and describes code that has changed. Delete it.
- **Excuse**: lets a hack slide, so it spreads. Delete it and report the hack as a finding, in the ticket's log if any. An issue opens only on my go-ahead.
- **Decision record**: an important, non-obvious decision - move it into an ADR (`domain-modeling`). Or a true, non-obvious reason that sits on no check - move it into the item's docstring.
- **Keep**: on the Keep list below. Make it true to the code.

**The Keep list:**

- **Why**: a reason the code can't show, on the line it explains - why a check exists (a security check names its attack), or why something that looks wrong is on purpose.
- **`// SAFETY:`** on every `unsafe` block: why the caller's duty is met.
- **Named rule**: names a rule ("we always use checked arithmetic") above the code that keeps it.
- **Clamp on purpose**: a saturating, wrapping or truncating operation where that loss is the behaviour wanted - `// saturating_sub - a negative balance shows as zero`.
- **Repetition on purpose**: repeated code kept because no generic or plain function fits, said once.
- **`ponytail:` marker**: a deliberate shortcut naming its ceiling and upgrade path - `ponytail-debt` harvests these.

Done when every comment in the scope is sorted and acted on.

## 2. Ratchet

- **Lint rule**: add one that fails when the non-docstring comments in its files pass the ceiling. On a repeat run, widen it to cover this scope.
- **Ceiling**: the count of keeps in the rule's files, recounted each run. Between runs, only a new keep raises it, by one, in the commit that adds it.
- **Copy**: if the repo lacks `cleanup-comments/SKILL.md`, copy this file unchanged into the folder your harness loads repo skills from, so anyone can rerun it.

Done when the rule covers the scope and passes at the ceiling.

## 3. Docstrings

In the scope, every struct, enum, trait and function needs a docstring, methods and private items included, plus every field, variant and constant. With no docstring syntax, the comment block above the item is one. Skip a function whose name is its whole contract - its docstring could only restate the name.

A docstring states the item's **contract**: what it does or holds, what it takes and returns, what it changes beyond its return value, when it fails and with what error, and any invariant it keeps.

Read the body first. Write a summary line, then a line per part of the contract the name and signature leave out.

A field's docstring says what it is, then why it's there - and if it copies something it could look up, what that copy costs. A constant's says what it is, then why it's that number.

Rewrite every docstring that drifts from the code or only restates the name.

Done when each such item's docstring states its contract as the code stands.
