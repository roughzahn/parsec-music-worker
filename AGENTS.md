# Repository working rules

## Source of truth
- Read this file and the repository README before making changes.
- For cross-service behavior or production operations, also read the Parsec architecture reference: [parsec-media-gateway/docs/ARCHITECTURE.md](https://github.com/roughzahn/parsec-media-gateway/blob/main/docs/ARCHITECTURE.md).
- Treat checked-in code, Compose files, scripts and GitHub Actions workflows as authoritative. Never infer a deployment path from a component's name or from a previous conversation. If docs and executable configuration disagree, stop and reconcile them.

## Git and review
- Base work on `main`. Use a short-lived PR branch only when needed for CI/review; merge through the repository's normal green-CI process and delete the branch afterward.
- Do not overwrite, reset, switch away from, or clean up a user's existing worktree/branch or uncommitted changes.
- Keep changes focused. Do not add helper scripts, workflows, services, compatibility layers or infrastructure unless the task requires them.

## Engineering
- Follow TDD for behavior changes: add a failing test, implement the smallest change, then refactor.
- Run the repository's relevant tests and CI-equivalent validation before proposing merge.
- Keep configuration, credentials and persistent runtime data out of source control.

## Production safety
- Never perform a manual production SSH deployment, image pull, container recreation, Compose edit or server-side cleanup as a substitute for an existing pipeline.
- Identify the owning release and deployment workflows before changing or deploying a component. A Release workflow may only publish an artifact; it does not imply deployment.
- Do not report a release or deployment as successful until the corresponding GitHub Actions run and required health/version checks have completed successfully.
- Production changes require explicit user authorization. Do not deploy merely because a build or release succeeded.

## Repository responsibilities
This repository owns CPU/GPU analysis worker code, Dockerfiles, worker release images and the Windows GPU updater. The CPU worker is part of the default production Compose stack and is updated by the Gateway repository's Deploy workflow. The Windows GPU worker is a separate host deployment and is updated with `scripts/windows/gpu-worker/update-gpu-worker.ps1`; the vServer Gateway Deploy does not update it.

The GPU worker's persistent device identity is stored on the Windows host. Do not delete, regenerate or relocate it during ordinary updates. Keep the CPU and GPU release tags distinct (`:stable-cpu`, `:stable-gpu`).
