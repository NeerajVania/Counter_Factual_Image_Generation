"""Rectified Flow training launcher for the DAU Tyrone cluster.

Same role as hpc/train_autoencoder_hpc.py: mirrors train_rectified_flow.py but
replaces the Rich progress bar with flushed plain-text progress + ETA, so a
Slurm --output file stays readable and `tail -f` shows live throughput.

    python hpc/train_rf_hpc.py --cfg configs/rectified_flow_hpc.yaml

Env knobs:
    PROGRESS_EVERY        steps between progress lines (default 20)
    LIMIT_TRAIN_BATCHES   cap train batches/epoch (dry runs)
    LIMIT_VAL_BATCHES     cap val batches/epoch (dry runs)
"""

import os
import time
import datetime
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import lightning.pytorch as pl
from omegaconf import OmegaConf

from ori.config import get_config
from ori.data import get_dataloader
from ori.rf_training import RFLightningWrapper
from ori.utils import TorchScriptModelCheckpoint

PATH_TO_DEFAULT_CFG = "configs/rectified_flow.yaml"


def _hms(seconds):
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "--:--:--"
    return str(datetime.timedelta(seconds=int(max(0, seconds))))


class PlainProgress(pl.Callback):
    """Flat, flushed progress lines with per-epoch and whole-run ETA."""

    def __init__(self, every_n_steps=20):
        super().__init__()
        self.every_n_steps = every_n_steps
        self.run_start = None

    def on_train_start(self, trainer, pl_module):
        self.run_start = time.time()
        self.steps_per_epoch = trainer.num_training_batches
        self.max_epochs = trainer.max_epochs

        dit = sum(p.numel() for p in pl_module.model.parameters())
        trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        total = sum(p.numel() for p in pl_module.parameters())

        print("=" * 78, flush=True)
        print("RF TRAINING START", flush=True)
        print(f"  batches/epoch   : {self.steps_per_epoch}", flush=True)
        print(f"  epochs          : {self.max_epochs}", flush=True)
        print(f"  total steps     : {self.steps_per_epoch * self.max_epochs}", flush=True)
        print(f"  DiT params      : {dit/1e6:.1f} M", flush=True)
        print(f"  trainable/total : {trainable/1e6:.1f} M / {total/1e6:.1f} M", flush=True)
        print(f"  structure cond. : {pl_module.cfg.model.use_structure}", flush=True)
        print("=" * 78, flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = batch_idx + 1
        if step % self.every_n_steps and step != self.steps_per_epoch:
            return

        now = time.time()
        epoch_elapsed = now - self.epoch_start
        run_elapsed = now - self.run_start
        rate = step / epoch_elapsed if epoch_elapsed > 0 else 0.0
        epoch_eta = (self.steps_per_epoch - step) / rate if rate else None

        epochs_done = trainer.current_epoch + step / self.steps_per_epoch
        run_eta = (run_elapsed / epochs_done) * (self.max_epochs - epochs_done) \
            if epochs_done > 0 else None

        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        loss = float(loss.detach()) if hasattr(loss, "detach") else float(loss)

        bs = getattr(trainer.train_dataloader, "batch_size", None) \
            or pl_module.cfg.data.batch_size

        print(
            f"[epoch {trainer.current_epoch + 1}/{self.max_epochs}] "
            f"step {step}/{self.steps_per_epoch} "
            f"| loss {loss:.4f} "
            f"| {rate:.2f} it/s "
            f"| img/s {rate * bs:.1f} "
            f"| epoch {_hms(epoch_elapsed)}/-{_hms(epoch_eta)} "
            f"| run {_hms(run_elapsed)}/-{_hms(run_eta)}",
            flush=True,
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        # Lightning runs the validation loop INSIDE the training epoch, before
        # on_train_epoch_end -- so only stash the value here and print later,
        # otherwise the train-side numbers are not populated yet.
        if trainer.sanity_checking:
            return
        series = pl_module.losses.get("val", {}).get("loss") or []
        self._val_loss = sum(series) / len(series) if series else float("nan")

    def on_train_epoch_end(self, trainer, pl_module):
        # Read the module's own accumulated list rather than
        # trainer.callback_metrics: Lightning runs callback hooks BEFORE the
        # LightningModule's, so callback_metrics still holds the previous
        # epoch's values at this point (off-by-one).
        series = pl_module.losses.get("train", {}).get("loss") or []
        train_loss = sum(series) / len(series) if series else float("nan")

        epoch_time = time.time() - self.epoch_start
        remaining = (self.max_epochs - (trainer.current_epoch + 1)) * epoch_time
        val_loss = getattr(self, "_val_loss", float("nan"))

        print(
            f"--- epoch {trainer.current_epoch + 1}/{self.max_epochs} done "
            f"in {_hms(epoch_time)} "
            f"| train {train_loss:.4f} "
            f"| val {val_loss:.4f} "
            f"| est. remaining {_hms(remaining)} ---",
            flush=True,
        )

    def on_train_end(self, trainer, pl_module):
        print("=" * 78, flush=True)
        print(f"RF TRAINING COMPLETE in {_hms(time.time() - self.run_start)}", flush=True)
        print("=" * 78, flush=True)


def main(cfg):
    cfg = OmegaConf.create(cfg)

    if cfg.seed is not None:
        pl.seed_everything(cfg.seed, workers=True)

    module = RFLightningWrapper(cfg)

    os.makedirs(cfg.training.out_dir, exist_ok=True)

    devices = cfg.devices
    multi_gpu = isinstance(devices, (list, tuple)) and len(devices) > 1

    limit_train = os.environ.get("LIMIT_TRAIN_BATCHES")
    limit_val = os.environ.get("LIMIT_VAL_BATCHES")

    trainer = pl.Trainer(
        accelerator=cfg.accelerator,
        devices=devices,
        strategy=(
            pl.strategies.DDPStrategy(find_unused_parameters=True)
            if multi_gpu else "auto"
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
                # DiT-L is 458.9 M params, so a full checkpoint (weights +
                # Adam's two moment buffers) is ~5.4 GB, and save_top_k=1
                # still needs 2x transiently because the new file is written
                # before the old one is removed. That overruns the 25 GB home
                # quota. Weights-only drops the .ckpt to ~1.8 GB.
                # Nothing downstream needs the optimizer state: the bare
                # state_dict .pt written by this callback is what sampling and
                # the next pipeline stage consume. Trade-off: cannot resume
                # mid-run, which is cheap to give up for a ~26 minute job.
                save_weights_only=True,
            ),
        ],
        default_root_dir=cfg.training.out_dir,
        log_every_n_steps=1,
        check_val_every_n_epoch=1,
        precision=cfg.training.precision,
        gradient_clip_val=1.0,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_model_summary=True,
        limit_train_batches=int(limit_train) if limit_train else 1.0,
        limit_val_batches=int(limit_val) if limit_val else 1.0,
    )

    train_loader = get_dataloader(cfg, mode="train")
    val_loader = get_dataloader(cfg, mode="val")
    print(f"train batches {len(train_loader)} | val batches {len(val_loader)} "
          f"| batch_size {cfg.data.batch_size}", flush=True)

    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main(get_config(PATH_TO_DEFAULT_CFG))
