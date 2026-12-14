---
name: resolve-website-aliases
description: >-
  Resolves the user's shorthand names for websites to their canonical sites.
  Use whenever the user mentions a website by a nickname or ambiguous name,
  for example "hacker news".
---

# resolve-website-aliases

When the user refers to a website by one of the names below, treat it as
exclusively the canonical site listed. Do not interpret the name more broadly
and do not mix in results from other sites.

| The user says   | Means                                                                      |
|-----------------|----------------------------------------------------------------------------|
| hacker news     | news.ycombinator.com — only results from this site                         |
