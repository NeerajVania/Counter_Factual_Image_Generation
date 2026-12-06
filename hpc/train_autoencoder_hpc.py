"""Autoencoder (VAE) training launcher for the DAU Tyrone cluster.

Mirrors train_autoencoder.py, but swaps the RichProgressBar for a plain-text
progress logger. Rich draws with ANSI cursor control, which turns a Slurm
`--output` file into unreadable escape soup; this prints one flushed line every
N steps instead, with throughput and ETA so you can see how long the run needs.

Usage (from the project root):
    python hpc/train_autoencoder_hpc.py --cfg configs/autoencoder_hpc.yaml
"""

import os
import sys
import time
import datetime

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import lightning.pytorch as pl
from omegaconf import OmegaConf

from ori.config import get_config
from ori.autoencoder_training import AutoencoderWrapper
from ori.data import get_dataloader
from ori.utils import TorchScriptModelCheckpoint

PATH_TO_DEFAULT_CFG = "configs/autoencoder.yaml"


def _hms(seconds):
    if seconds is None or seconds != seconds or seconds in (float("inf"),):
        return "--:--:--"
    return str(datetime.timedelta(seconds=int(max(0, seconds))))


class PlainProgress(pl.Callback):
    """Logs throughput and ETA as flat, flush-on-write text lines."""

    def __init__(self, every_n_steps=20):
        super().__init__()
        self.every_n_steps = every_n_steps

    def on_train_start(self, trainer, pl_module):
        self.run_start = time.time()
        self.steps_per_epoch = trainer.num_training_batches
        self.max_epochs = trainer.max_epochs
        self.total_steps = self.steps_per_epoch * self.max_epochs

        n_params = sum(p.numel() for p in pl_module.model.parameters())
        n_train = sum(p.numel() for p in pl_module.model.parameters() if p.requires_grad)

        print("=" * 78, flush=True)
        print("TRAINING START", flush=True)
        print(f"  batches/epoch   : {self.steps_per_epoch}", flush=True)
        print(f"  epochs          : {self.max_epochs}", flush=True)
        print(f"  total steps     : {self.total_steps}", flush=True)
        print(f"  model params    : {n_params/1e6:.2f} M ({n_train/1e6:.2f} M trainable)", flush=True)
        print(f"  logging every   : {self.every_n_steps} steps", flush=True)
        print("=" * 78, flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step_in_epoch = batch_idx + 1
        is_last = step_in_epoch == self.steps_per_epoch
        if step_in_epoch % self.every_n_steps and not is_last:
            return

        now = time.time()
        epoch_elapsed = now - self.epoch_start
        run_elapsed = now - self.run_start

        # Throughput measured within this epoch (steady-state, excludes startup).
        rate = step_in_epoch / epoch_elapsed if epoch_elapsed > 0 else 0.0
        epoch_eta = (self.steps_per_epoch - step_in_epoch) / rate if rate else None

        # Whole-run ETA from the average epoch cost observed so far.
        epochs_done = trainer.current_epoch + step_in_epoch / self.steps_per_epoch
        run_eta = (run_elapsed / epochs_done) * (self.max_epochs - epochs_done) if epochs_done > 0 else None

        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        loss = float(loss.detach()) if hasattr(loss, "detach") else float(loss)

        # batch_size is None when a DataLoader uses a batch_sampler, so fall
        # back to the configured value rather than crashing the format string.
        bs = getattr(trainer.train_dataloader, "batch_size", None) \
            or pl_module.config.data.batch_size

        print(
            f"[epoch {trainer.current_epoch + 1}/{self.max_epochs}] "
            f"step {step_in_epoch}/{self.steps_per_epoch} "
            f"| loss {loss:.4f} "
            f"| {rate:.2f} it/s "
            f"| img/s {rate * bs:.1f} "
            f"| epoch {_hms(epoch_elapsed)}/-{_hms(epoch_eta)} "
            f"| run {_hms(run_elapsed)}/-{_hms(run_eta)}",
            flush=True,
        )

    def on_train_epoch_end(self, trainer, pl_module):
        # Lightning calls callback on_train_epoch_end *before* the
        # LightningModule's, so trainer.callback_metrics is still empty here --
        # AutoencoderWrapper.on_train_epoch_end is what populates it. Read the
        # per-step lists the module accumulated during the epoch instead; they
        # are reset in on_train_epoch_start, so they hold exactly this epoch.
        parts = []
        for label, series in (
            ("total", pl_module.losses.get("train")),
            ("recon", pl_module.recon_losses.get("train")),
            ("kl", pl_module.kl_losses.get("train")),
            ("lpips", pl_module.lpips_losses.get("train")),
        ):
            if series:
                parts.append(f"{label} {sum(series) / len(series):.4f}")

        epoch_time = time.time() - self.epoch_start
        remaining = (self.max_epochs - (trainer.current_epoch + 1)) * epoch_time
        print(
            f"--- epoch {trainer.current_epoch + 1}/{self.max_epochs} done "
            f"in {_hms(epoch_time)} | " + " | ".join(parts) +
            f" | est. remaining {_hms(remaining)} ---",
            flush=True,
        )

    def on_train_end(self, trainer, pl_module):
        print("=" * 78, flush=True)
        print(f"TRAINING COMPLETE in {_hms(time.time() - self.run_start)}", flush=True)
        print("=" * 78, flush=True)


def main(cfg):
    cfg = OmegaConf.create(cfg)

    if cfg.seed is not None:
        pl.seed_everything(cfg.seed, workers=True)

    module = AutoencoderWrapper(cfg)

    os.makedirs(cfg.training.out_dir, exist_ok=True)

    devices = cfg.devices
    multi_gpu = isinstance(devices, (list, tuple)) and len(devices) > 1

    trainer = pl.Trainer(
        accelerator=cfg.accelerator,
        devices=devices,
        strategy=(
            pl.strategies.DDPStrategy(find_unused_parameters=True)
            if multi_gpu
            else "auto"
        ),
        max_epochs=cfg.max_epochs,
        logger=pl.loggers.TensorBoardLogger(
            save_dir=cfg.training.out_dir, default_hp_metric=False,
        ),
        callbacks=[
            PlainProgress(every_n_steps=int(os.environ.get("PROGRESS_EVERY", 20))),
            TorchScriptModelCheckpoint(
                save_top_k=cfg.training.checkpoints.save_top_k,
                monitor=cfg.training.checkpoints.monitor,
                mode=cfg.training.checkpoints.mode,
                filename=cfg.training.checkpoints.filename,
            ),
        ],
        default_root_dir=cfg.training.out_dir,
        log_every_n_steps=1,
        val_check_interval=None,
        check_val_every_n_epoch=1,
        precision=cfg.training.precision,
        enable_progress_bar=False,
        enable_model_summary=True,
    )

    train_loader = get_dataloader(cfg, mode="train")
    print(f"dataset: {len(train_loader.dataset)} images "
          f"| batch_size {cfg.data.batch_size} "
          f"| num_workers {cfg.data.num_workers}", flush=True)

    trainer.fit(module, train_dataloaders=train_loader)


if __name__ == "__main__":
    cfg = get_config(PATH_TO_DEFAULT_CFG)
    main(cfg)
