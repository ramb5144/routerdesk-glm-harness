# Router Desk GLM and harness

This repository collects the Python GLM-5.3 client and AWS lifecycle harness used with Router Desk, plus the Electron main-process, preload, and local-server TypeScript sources recoverable from the installed app's source maps.

## What is included

- `agent_glm53.py` and `glm_*.py`: streaming client, tools, local Docker sandbox, server client, and prompt profiles.
- `scripts/aws_glm53.py`: tagged, short-lived AWS deployment helper.
- `scripts/router_desk_aws.py` and `scripts/router_desk_chat.py`: JSON-lines bridges used by Router Desk.
- `routerdesk-app/`: Electron main/preload and Node server sources recovered from the installed app bundle's source maps.
- `tests/`: the Python unit and bridge tests that accompanied the harness.

This is not a complete, buildable Router Desk desktop-app project. The installed app contained its compiled React renderer, but not the original renderer source or build configuration. The renderer bundle and the packaged app binary are not included here.

## Requirements

- macOS for the Router Desk integration and local Docker sandbox.
- Python 3, Docker Desktop, AWS CLI, `ssh`, and `ssh-keygen` for the AWS-backed workflow.
- An AWS profile with the required EC2, SSM, Pricing, Service Quotas, and STS access in `us-east-1`; the account must have capacity/quota for the configured GPU instance.
- The pinned Python container image must already be available locally. The harness does not download it automatically:

  ```sh
  docker pull python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1
  ```

The AWS helper downloads the configured model shards to the temporary server and builds the pinned `llama.cpp` revision. The model download is about 76.8 GB. AWS charges depend on current rates and time to download, build, and run the model.

## AWS workflow

`plan` performs AWS reads and prints an estimate; it does not create resources. Review that estimate before starting anything:

```sh
python3 scripts/aws_glm53.py plan --profile YOUR_AWS_PROFILE
python3 scripts/aws_glm53.py start --profile YOUR_AWS_PROFILE
python3 scripts/aws_glm53.py status --profile YOUR_AWS_PROFILE
python3 scripts/aws_glm53.py tunnel --profile YOUR_AWS_PROFILE
```

The helper is restricted to `us-east-1`, caps its estimate at $5/hour, and limits a run to 60 minutes with a configurable idle timeout. These limits do not include every possible AWS charge. Stop and clean up the tagged run when finished:

```sh
python3 scripts/aws_glm53.py stop --profile YOUR_AWS_PROFILE
python3 scripts/aws_glm53.py cleanup --profile YOUR_AWS_PROFILE
```

The helpers use the AWS CLI's normal credential chain. They do not copy AWS credentials to the server. Local run state, generated SSH keys, and progress files are stored under `.aws-glm53/` and are ignored by Git.

## Running the chat harness

With the server ready and the SSH tunnel open, run:

```sh
python3 agent_glm53.py --workdir sandbox --permissions sandbox
```

The default `sandbox` mode runs file and command tools in the pinned Docker container and mounts only the selected workspace. Docker must be running. The explicit `--permissions full` mode runs tools with the current Mac account's normal filesystem and command access. Do not use a home directory or this repository as the sandbox workspace.

Router Desk launches the JSON-lines bridges itself; `scripts/router_desk_aws.py` owns the AWS lifecycle integration, while `scripts/router_desk_chat.py` owns a persistent chat worker and its workspace.

## Tests

Run the local Python suite with:

```sh
python3 -m unittest discover -s tests -v
```

The optional native local-model dependency is pinned in `requirements-local.txt`. The AWS deployment helper itself uses the AWS CLI rather than Python AWS credentials or SDKs.

## Private runtime data

Do not commit AWS credentials, SSH private keys, `.aws-glm53/`, `.routerdesk/`, chat histories, model weights, generated logs, or live validation reports. The repository ignore rules exclude the runtime state and output directories.

The default `astra-local` prompt is a compact third-party-inspired adaptation; its full upstream prompt archive is intentionally not included. See [`prompts/README.md`](prompts/README.md) for provenance.
