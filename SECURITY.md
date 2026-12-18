# Security policy

## Reporting a vulnerability

Please do not open a public issue, discussion or pull request for a security problem.

Report it privately through GitHub: on this repository's **Security** tab, choose **Report a vulnerability**. The
report is visible only to the maintainers. We will acknowledge it, keep you informed while we fix it, and credit you
in the advisory if you wish.

Include what you found, how to reproduce it, and its impact as you see it.

## Scope

- The `generator-jukebox` package in this repository, its examples, tools and the Claude Code skill and agent
  under `.claude/`.
- The Physicl API it calls is in scope only through this package's use of it. Do not test it with load, or with
  accounts and data that are not yours.

## Supported versions

Fixes go into the latest release on `main`.
