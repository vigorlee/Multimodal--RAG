# Security policy

This repository is a research prototype and is not currently maintained as a production service. Do not expose the Gradio or update APIs to untrusted networks without adding authentication, request limits, input validation, and deployment isolation.

## Reporting a vulnerability

Please report security issues privately to `limingyi@bit.edu.cn`. Include the affected file or endpoint, impact, reproduction steps, and a minimal proof of concept. Do not open a public issue for an unpatched credential or remotely exploitable vulnerability.

## Credentials and private data

- Load credentials from the environment or a secret manager.
- Never commit API keys, access tokens, private model URLs, unpublished datasets, or personally identifying robot logs.
- Treat any credential that has entered Git history as compromised. Removing it from the latest commit is not sufficient; revoke or rotate it first, then coordinate a history rewrite.
- Review images, point clouds, room maps, and robot recordings for people, location identifiers, and redistribution rights before publishing them.

## Untrusted inputs

The demo accepts uploaded ZIP archives and images. The current extractor rejects absolute paths and path traversal, but uploaded content should still be processed in a disposable, least-privileged environment with strict size and resource limits.

