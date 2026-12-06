# Running OrdinalDiffusionModels on the DAU Tyrone cluster

Everything below was verified by logging into `<cluster-ip>` as `<username>`.

## What's on the cluster

**Login:** `ssh <username>@<cluster-ip>` — master node is `master`, Rocky Linux 9.4.
Port 22 is reachable from the campus network (tested from `10.200.23.182`).

**Your Slurm account is `f202691001`** — *not* `faculty1` as the manual's sample
scripts show. Jobs submitted with `--account=faculty1` will be rejected.

### Available modules (`module avail`)

```
/apps/utils/modulefiles
  anaconda3-2025-12-2   cuda-13.0   MATLAB-R2026a   NanoLabo/1.0   ollama   sumo-1.26.0

/usr/share/Modules/modulefiles
  dot   module-git   module-info   modules   null   use.own
```

That's the whole list. Note what is *not* there: no standalone python, no gcc
toolchain module, no openmpi module, no VS Code, no vLLM — despite the manual's
application table listing them. CUDA is **13.0** only (not 12.x).

### Partitions (all nodes idle, no time limit)

| Partition         | Node     | GRES flag                 | GPU mem |
|-------------------|----------|---------------------------|---------|
| `rtx6000-mig` *(default)* | gpunode1 | `--gres=gpu:1g.24gb:1` | 24 GB   |
| `rtx6000-fullgpu` | gpunode1 | `--gres=gpu:rtx_pro:1`    | 96 GB   |
| `h200-mig`        | gpunode2 | `--gres=gpu:1g.18gb:1`    | 18 GB   |
| `h200-fullgpu`    | gpunode2 | `--gres=gpu:h200:1`       | 141 GB  |
| `cpu`             | gpunode1,2 | —                       | —       |

`rtx6000-mig` is the **default** partition, so always pass `--partition`
explicitly. Each GPU node has 192 CPU cores and 386 GB RAM.

Full GRES per node:
- `gpunode1`: `gpu:rtx_pro:1`, `gpu:1g.24gb:4`
- `gpunode2`: `gpu:h200:1`, `gpu:1g.18gb:7`

### GPUs — this determines your PyTorch build

| Node     | GPU                                | Compute cap | Memory  |
|----------|------------------------------------|-------------|---------|
| gpunode1 | NVIDIA RTX PRO 6000 Blackwell SE ×2 | **12.0** (sm_120) | 96 GB each |
| gpunode2 | NVIDIA H200 NVL ×2                 | **9.0** (sm_90)  | 141 GB each |

Driver `595.71.05` on both.

**This is the one real porting problem.** `pyproject.toml` pins `torch==2.6.0`,
whose wheels ship CUDA 12.4 kernels that stop at sm_90. That works on the H200
node but **cannot run on the Blackwell node** — you'd get
`no kernel image is available for execution on the device`.

`hpc/setup_env.sh` installs **torch 2.8.0 + cu128** instead, which covers sm_90
*and* sm_120, so one environment runs on every partition. This is a deliberate
deviation from the pin; if you need to reproduce published numbers exactly,
install `torch==2.6.0` and restrict yourself to `h200-fullgpu`.

### Python / conda

Conda lives at `/apps/compilers/anaconda3-2025-12-2` (conda 26.1.1), loaded via
`module load anaconda3-2025-12-2`. Existing envs:

| Env       | Python  | Verdict |
|-----------|---------|---------|
| `base`    | 3.13.9  | no torch |
| `pytorch` | 3.9.18  | **no torch installed at all** — despite the name |
| `tf-gpu`  | —       | TensorFlow |

So the manual's `conda activate pytorch` recipe will not work for this project:
the env is Python 3.9 (project requires `>=3.11`) and has no torch. The env
directory `/apps/compilers/anaconda3-2025-12-2/envs` is **not writable** by you,
so you cannot fix it in place — hence a private env under `$HOME/envs/ori`.

### Other facts

- Storage: `/home` 98 TB (13 TB used), `/apps` 30 TB. Per-user quota was not
  checked — run `quota -s` to confirm you have room for the dataset.

### Networking: install on master, run offline on compute nodes

This one costs you a wasted job if you don't know it.

| Node | HTTPS to pypi.org / repo.anaconda.com |
|---|---|
| `master` (login) | **works** |
| `gpunode1`, `gpunode2` (compute) | **fails** — TLS interception |

Compute nodes sit behind a TLS-intercepting middlebox that presents a
self-signed certificate. Its root CA is in **neither** `certifi` **nor** the
system bundle (`/etc/pki/tls/certs/ca-bundle.crt`), so every Python HTTPS client
fails there with:

```
SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED]
  certificate verify failed: self-signed certificate in certificate chain'))
```

There are no `*_proxy` env vars set, and pointing at the system CA bundle does
**not** help (verified on gpunode1). Consequences:

- **Never `pip install` / `conda install` inside an sbatch job.** Build the
  environment on the master node (`hpc/setup_env.sh`), which is why
  `hpc/setup_env.sbatch` exists only as a fallback and is *not* the recommended
  path — it fails at `conda create`.
- **Pre-download every model weight on the master node.** Anything that lazily
  fetches at runtime will crash mid-job:
  - LPIPS/VGG16 for the VAE criterion → `python hpc/prefetch_weights.py`,
    cached in `$TORCH_HOME` (`~/.cache/torch`).
  - RETFound-DINOv2 for the RF/diffusion runs → must be pulled into
    `$HF_HOME` on master first, then run the job with `HF_HUB_OFFLINE=1`.
- If you ever do need network inside a job, ask the cluster admin for the
  intercepting root CA and point `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE`/
  `conda config --set ssl_verify` at it.

## Setup steps

Your code is already uploaded to `~/BMP-project/` on the cluster
(`OrdinalDiffusionModels/` and `RETFound_ref/`).

### 1. Build the environment (one time, ~10 min)

```bash
bash ~/BMP-project/OrdinalDiffusionModels/hpc/setup_env.sh
```

### 2. Smoke-test the GPU

```bash
cd ~/BMP-project/OrdinalDiffusionModels
sbatch hpc/smoke_test.sbatch
squeue -u $USER
# then read smoke-<jobid>.out
```

This confirms torch sees the GPU, that the installed wheel has kernels for that
specific compute capability, that bf16 autocast works (training uses
`bf16-mixed`), and that `ori` imports.

### 2b. Autoencoder (VAE) training — ready to run now

This stage needs no extra weights or tokens; `dataset/` is all it uses.

```bash
cd ~/BMP-project/OrdinalDiffusionModels
sbatch hpc/train_autoencoder.sbatch
bash hpc/watch.sh            # follows the newest ae-*.out
```

Config is [configs/autoencoder_hpc.yaml](../configs/autoencoder_hpc.yaml), layered
on top of `configs/autoencoder.yaml`. It fixes three things that stop the stock
config from running at all:

1. **`data.encoder_transform` is missing from `configs/autoencoder.yaml`**, but
   `get_dataloader()` reads it unconditionally — `ConfigAttributeError` before
   step 1.
2. **`devices: 'auto'` silently selects DDP.** `train_autoencoder.py` branches on
   `len(cfg.devices) > 1`, and `len('auto') == 4`. Pinned to `[0]`.
3. **`data.root_dir` needs a trailing slash** — it is string-concatenated with
   the CSV's `image_path` (`root_dir + image_path`), not path-joined.

Progress output (every 20 steps, `PROGRESS_EVERY` to change):

```
[epoch 1/100] step 60/220 | loss 0.4529 | 3.70 it/s | img/s 59.3 | epoch 0:00:16/-0:00:43 | run 0:00:16/-1:38:42
```

The `-` values are ETAs: time left in the epoch, and time left in the whole run.
`hpc/train_autoencoder_hpc.py` is used instead of `train_autoencoder.py` because
the latter installs `LitProgressBar` (a `RichProgressBar`), which renders with
ANSI cursor control and turns a Slurm log file into unreadable escape sequences.

### 3. Fill in the things the config doesn't have yet

`configs/rectified_flow.yaml` ships with placeholders that **must** be set before
training will start:

```yaml
data:
  csv_file: 'INSERTPATH'   # <- EyePACS metadata CSV
  root_dir: 'INSERTPATH'   # <- image root, prefixed to each csv `image_path`
vae:
  checkpoint: 'model_weights/VAE/checkpoints/model.pt'   # <- must exist
```

The CSV is read by `EyePacsDataset` and needs these columns:
`session_image_quality`, `diagnosis_image_dr_level`, `image_path`, `confidence`,
`image_side`, `patient_id`.

Pretrained weights (VAE + encoder) come from Zenodo:

```bash
cd ~/BMP-project/OrdinalDiffusionModels
python download_model_weights.py --model base
```

The RETFound-DINOv2 encoder (`RETFound_dinov2_meh`) is a **gated** HuggingFace
repo. Request access, then:

```bash
printf '%s' 'hf_yourtoken' > ~/.hf_token && chmod 600 ~/.hf_token
```

`train_rf.sbatch` picks that file up automatically.

Dataset upload — from your Windows machine (MobaXterm's file panel also works):

```bash
scp -r /path/to/eyepacs <username>@<cluster-ip>:/home/<username>/BMP-project/data/
```

### 4. Train

```bash
cd ~/BMP-project/OrdinalDiffusionModels
sbatch hpc/train_rf.sbatch
squeue -u $USER
tail -f rf-<jobid>.out
```

Checkpoints and TensorBoard logs land in `./out_rf` (from
`training.out_dir`), relative to the submit directory.

## Notes / gotchas

- **`fundus-image-toolbox` is not installed.** It's in `pyproject.toml` but is
  imported only by `src/ori/data/image_quality.py`, which no training entry
  point touches, and it conflicts on torch pins. Install it in a throwaway env
  if you need that script.
- The project is installed with `pip install -e . --no-deps` so pip can't
  silently downgrade torch back to 2.6.0 and break the Blackwell node.
- `devices: 'auto'` in the yaml means Lightning grabs every GPU it can see.
  Slurm only exposes what you requested via `--gres`, so with `:1` you get
  single-GPU. For both cards on a node use `--gres=gpu:h200:2`; the training
  script already switches to DDP when `cfg.devices` is a list of >1.
- CLI overrides use `/` for nesting, e.g.
  `python train_rectified_flow.py --data/batch_size 8 --max_epochs 50`
  (see `src/ori/config.py`). Any leaf key in the yaml is overridable.
- Interactive debugging instead of batch:
  ```bash
  srun --account=f202691001 --partition=h200-fullgpu --gres=gpu:h200:1 \
       --cpus-per-task=8 --time=01:00:00 --pty bash
  ```
- Useful: `sinfo`, `squeue -u $USER`, `scancel <jobid>`,
  `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS`.
