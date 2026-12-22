# Security policy

## Reporting a vulnerability

Report it privately, not in a public issue:

- email hello@reliarobotics.com with "security" in the subject, or
- a [GitHub security advisory](https://github.com/stock-code/relia/security/advisories/new) on
  this repository.

Say what you ran, what happened, and what an attacker gains. We acknowledge within 3 working days
and tell you what we plan to do and when. Credit is yours to take or decline.

## Supported versions

relia is pre-1.0: only the latest commit on `main` gets fixes.

## What relia trusts, and what it doesn't

relia is a local command-line tool: no hosted service, accounts or telemetry.

- `relia review` serves a page on `127.0.0.1` only. It refuses verdict posts from other origins,
  caps their size, and writes only to the run folder you pointed it at.
- Checkpoint configs come from a local folder or a Hugging Face Hub ID (`owner/name`); anything
  else is refused before a network call.
- The SO-101 model files are downloaded from a pinned commit and checked against SHA-256 digests
  before they are cached.
- `relia run`, `relia race`, `relia race-eval` and the arm commands load the checkpoints and run
  the commands you give them, on your machine, with your permissions. A checkpoint can contain
  code. Only run checkpoints and commands you trust: relia does not sandbox them.
- Rows, datasets and eval files you pass in are read as data. A malformed file should give exit 2
  and a message, never code execution; if you find otherwise, that's a vulnerability.
- `relia check-server` and `relia guard --server` talk to a remote policy server you name. A
  token for it comes only from the `RELIA_SERVER_TOKEN` environment variable, never from the
  command's arguments, which other users on the machine can read with `ps`. Set it from a file
  or a secrets manager: typed inline before the command, it lands in your shell history. relia
  never prints it: it is replaced by `***` in error messages and in what the server says about
  itself, a value with a control character in it (a pasted newline) is refused before anything
  is sent, and a redirect to another host or from https to http is followed without it.
- Replies from an Isaac-GR00T server (`zmq://`) are decoded without pickle (`allow_pickle=False`):
  object arrays, which would need it, are refused unread. A reply can't run code on your machine.
