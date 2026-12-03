# NIM with an external KV cache (Tensormesh / LMCache)

**Status: Preview.** Written from the sources and checked piece by piece (below), not deployed on a cluster yet.

Tensormesh (LMCache) keeps the KV cache outside the model server, so a prefix computed by one pod is reused by
another pod, on any node. On plain vLLM that's a supported setup. On NVIDIA NIM it isn't. This note explains why,
how we can still do it, and what's left to prove. The Blueprint next to it,
`nim-lmcache-tensormesh-0.1.0.yaml`, implements the approach.

## Why NIM can't do it out of the box

| Blocker | What we found |
|---|---|
| NIM only has its own in-pod prefix cache: one pod, no reuse across nodes. | True. NIM 2.x runs vLLM, and its prefix cache is vLLM's, inside the pod. Cross-node reuse is what Tensormesh adds. |
| NVIDIA's LMCache integration is in Dynamo, not NIM; NIM documents no external KV connector. | True as documented. But NIM passes vLLM flags through (container args, or `NIM_PASSTHROUGH_ARGS`), so vLLM's `--kv-transfer-config` reaches the engine. What's missing is the `lmcache` package: the NIM image doesn't ship it. |
| `NIMService` has no generic `volumes`/`volumeMounts`, so the usual attach (init container → shared volume → serving container) doesn't work. | Half true. In NIM Operator 3.1.2 there are no volumes of our own, and init containers can't declare mounts. But the operator mounts the NIM's model store (`/model-store`, the NIMCache PVC) into every init container, and the NIM container mounts it too. That's our shared volume. |

## The approach

```
 NIMService pod (NIM Operator 3.1.2)
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ init: install-lmcache (bci/python:3.13)                                 │
 │   pip install lmcache==0.5.6 (wheels for the NIM's Python 3.12)         │
 │   → /model-store/.aif-lmcache/site      + boot/sitecustomize.py         │
 │                       │  same PVC, mounted by the operator              │
 │ NIM 2.1.6 (vLLM)      ▼                                                 │
 │   PYTHONPATH=/model-store/.aif-lmcache/boot → sitecustomize appends site│
 │   args: --kv-transfer-config {LMCacheMPConnector ...}  ─────────────────┼──► Tensormesh engine 0.5.6
 └─────────────────────────────────────────────────────────────────────────┘    (tcp :5555, shared by all pods)
```

1. **Install lmcache into the model store.** An init container runs `pip install --target` into
   `/model-store/.aif-lmcache/site`, choosing wheels for the NIM's Python, not its own. lmcache goes in with
   `--no-deps`. Then its dependencies go in, except torch, transformers, pytest and setuptools, which the NIM already
   has, so nothing heavy is downloaded twice (about 0.8 GB). A stamp file skips the install on restarts.
2. **Load it without shadowing the NIM.** `PYTHONPATH` points at a folder holding only a `sitecustomize.py`. It
   *appends* the lmcache folder to `sys.path`, so the NIM's own torch, numpy and vLLM always win, and only the
   missing packages come from the model store.
3. **Connect vLLM to Tensormesh.** The container args carry Tensormesh's connector config: LMCache's MP connector,
   the engine's address, and isolated IPC. They also carry `--no-enable-prefix-caching`. `PYTHONHASHSEED=0` makes
   every pod hash a prefix to the same key.

### The code (from the Blueprint's `NIMService`)

```yaml
storage:
  readOnly: false                      # the init container writes into the model store
initContainers:
- name: install-lmcache
  image: {repository: registry.suse.com/bci/python, tag: '3.13'}
  env:
  - {name: LMCACHE_VERSION, value: 0.5.6}   # = Tensormesh engine, built for the NIM's torch
  - {name: NIM_PYTHON, value: '3.12'}       # the NIM image's Python
  command: [/bin/sh, -c, "<install script, see the Blueprint>"]
env:
- {name: PYTHONPATH, value: /model-store/.aif-lmcache/boot}
- {name: PYTHONHASHSEED, value: '0'}
args:
- --no-enable-prefix-caching
- --kv-transfer-config
- '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both",
    "kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector",
    "kv_connector_extra_config":{"lmcache.mp.host":"tcp://<engine-service>","lmcache.mp.port":"5555",
                                 "lmcache.mp.isolated_ipc":true}}'
```

The core of the install script:

```sh
pip install --target /model-store/.aif-lmcache/site --python-version 3.12 --only-binary=:all: \
  --no-deps lmcache==0.5.6
pip install --target ... <lmcache's dependencies minus torch/transformers/pytest/setuptools>
echo 'import sys; sys.path.append("/model-store/.aif-lmcache/site")' > /model-store/.aif-lmcache/boot/sitecustomize.py
```

### Versions must match

LMCache's compiled GPU ops (`cuda_ops`) link against libtorch, so lmcache must be built for the same torch as the
NIM. It must also be the same version as the Tensormesh engine.

| | torch | Python | Source |
|---|---|---|---|
| NIM `llama-3.1-8b-instruct:2.1.6` | 2.13.0 (vLLM commit 5df63a72) | 3.12 | image config on nvcr.io, vLLM `requirements/cuda.txt` |
| NIM `llama-3.1-8b-instruct:2.1.7` | 2.14.0 (vLLM 0.33.0) | 3.12 | same |
| lmcache 0.5.6 (Tensormesh engine 0.5.6, latest supported) | built for 2.13.0 | wheels cp310–cp314 | LMCache `pyproject.toml` |
| lmcache 0.5.7–0.5.9 | built for 2.14.0 | | not supported by Tensormesh yet |

So the Blueprint uses **NIM 2.1.6 with lmcache 0.5.6**. NIM 2.1.7 can follow once Tensormesh supports lmcache ≥ 0.5.7.

## Use it

1. Install the Tensormesh engine with Tensormesh's Helm chart (release set `lm-v0.5.6_op-v1.0.7_ch-1.0.1`), with
   isolated IPC (their default).
2. Put the engine's Service in `lmcache.mp.host` and `lmcache.mp.port` in the Blueprint.
3. Apply the Blueprint where SUSE AI Factory runs (`kubectl apply -f nim-lmcache-tensormesh-0.1.0.yaml`), or import
   it in the Studio. Then deploy it to a GPU cluster. You need the NGC API key set, a default StorageClass (80 Gi),
   and PyPI or a mirror reachable from the GPU nodes.
4. Check it:
   - `kubectl logs <nim-pod> -c install-lmcache` should end with `installed lmcache-0.5.6-py3.12`.
   - The NIM log should show the LMCache banner and the MP connector connecting.
   - Send the same long prompt twice to two replicas: the second one should be faster to its first token.

Open WebUI (service `open-webui`, port 80) is the chat frontend; it talks to the NIM's OpenAI API.

## Checked so far

- NIMService and NIMCache validate against the NIM Operator 3.1.2 CRD schemas, including `initContainers`, `args`
  and `storage.readOnly`.
- The operator source (v3.1.2) mounts `/model-store` into init containers (`GetInitContainerVolumeMounts`). It sets
  no `command` on the NIM container, so `args` reach `/opt/nim/start_server.sh`.
- The NIM image tags and their Python, vLLM and CUDA versions (CUDA 13.0.2) come from the image configs on nvcr.io.
- The install script ran for real in `bci/python:3.13`, linux/arm64, as uid 1000. It installed lmcache 0.5.6 and its
  dependencies (787 MB) without torch or transformers, the second run skipped the install, and
  `lmcache.integration.vllm.lmcache_mp_connector` is in place.

## Open items (to prove on a GPU)

- **The import inside the NIM.** Does `lmcache`'s `cuda_ops` load against the NIM's own torch and CUDA, and does the
  connector work with the vLLM build in NIM 2.1.6?
- **Args through NIM.** NIM's docs say direct container args are passed to vLLM. The JSON value hasn't been seen
  reaching vLLM intact.
- **Shared memory.** Isolated IPC needs only a pod-private `/dev/shm`. The NIM pod has one, unlimited unless
  `storage.sharedMemorySizeLimit` is set. Not yet seen working with the engine.
- **Model store.** The init container writes into the NIMCache PVC, so it can't be read-only. NIMs that share one
  cache also share this folder.
- **Network.** The init container needs PyPI or a mirror. For air-gapped clusters, bake the folder into a small
  image instead.
- **Support.** NVIDIA doesn't support this. A NIM upgrade can change torch or vLLM and break it, so re-check the
  version table on every NIM bump.

## Alternatives

- **Tensormesh's own injection.** Tensormesh has a webhook that adds lmcache to a pod. It's enabled by the pod label
  `lmcache.ai/lmcache-inject: "true"` and the annotation `lmcache.ai/lmcache-engine: <engine>`. `NIMService`
  `spec.labels` and `spec.annotations` reach the pod, and NIM sets no `command`, so it could work on NIM too. It needs
  the engine in the same namespace as the NIM, and the version table above still applies. Not tried.
- **Supported setups.** Plain vLLM with `lmcache/vllm-openai:v0.5.6` (Tensormesh's own example), or NVIDIA Dynamo,
  where NVIDIA's LMCache integration lives.

## Sources

- NIM Operator v3.1.2: [NIMService CRD](https://github.com/NVIDIA/k8s-nim-operator/blob/v3.1.2/deployments/helm/k8s-nim-operator/crds/apps.nvidia.com_nimservices.yaml), [`nimservice.go`](https://github.com/NVIDIA/k8s-nim-operator/blob/v3.1.2/internal/controller/platform/standalone/nimservice.go), [`nimservice_types.go`](https://github.com/NVIDIA/k8s-nim-operator/blob/v3.1.2/api/apps/v1alpha1/nimservice_types.go)
- NIM LLM: [configuration](https://docs.nvidia.com/nim/large-language-models/latest/configuration.html), [release notes](https://docs.nvidia.com/nim/large-language-models/latest/release-notes.html)
- Tensormesh: [quickstart](https://docs.tensormesh.ai/installation/example), [full docs](https://docs.tensormesh.ai/llms-full.txt) (compatibility matrix, isolated IPC, injection webhook)
- LMCache: [v0.5.6 `pyproject.toml`](https://github.com/LMCache/LMCache/blob/v0.5.6/pyproject.toml), [MP configuration](https://docs.lmcache.ai/mp/configuration.html), [PyPI](https://pypi.org/project/lmcache/)
- vLLM: [requirements at 5df63a72](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/requirements/cuda.txt), [v0.33.0](https://github.com/vllm-project/vllm/blob/v0.33.0/requirements/cuda.txt)
