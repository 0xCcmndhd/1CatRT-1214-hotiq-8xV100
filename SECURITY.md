# Security Policy

Report a security issue through GitHub's private vulnerability reporting on this
repository (Security → Report a vulnerability), or open an issue if the report is not
sensitive.

Scope: the `hotiq-1214` overlay, the kit scripts and the docs in this repository. The
upstream engine and kits are not ours; report issues in them to their own projects.

This repository holds no credentials, no private keys and no model weights. The
`make check` target scans our files for secret-shaped strings and for tracked
private/backup/binary files.

The upstream vLLM security policy is kept as `SECURITY.upstream.md`.
