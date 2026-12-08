"""Two-GPU SAWM training with official splits, streaming JPEGs and local audit logs."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy


def init_data_worker(worker_id):
    # Preserve Lightning's rank-aware RNG initialization; prevent 96 OpenCV
    # threads per loader worker from competing with the simulator processes.
    from lightning_fabric.utilities.seed import pl_worker_init_function
    import cv2
    pl_worker_init_function(worker_id, rank=int(os.environ.get('RANK', '0')))
    cv2.setNumThreads(1)


class TrainingAudit(Callback):
    def on_fit_start(self, trainer, module):
        self.start = time.monotonic()
        torch.cuda.reset_peak_memory_stats(module.device)
        self.path = Path(trainer.default_root_dir) / f'rank{trainer.global_rank}-training.jsonl'
        self.grad_norm = None
        self.startup_checkpoint_saved = False
        self.epoch_start = None
        self.validation_start = None
        self.validation_seconds = 0.0

    def on_train_start(self, trainer, module):
        self.resume_step = trainer.global_step
        opt = trainer.optimizers[0]
        steps = [float(s['step']) for s in opt.state.values() if 'step' in s]
        row = dict(global_step=trainer.global_step, epoch=trainer.current_epoch,
                   optimizer=type(opt).__name__, optimizer_state_entries=len(opt.state),
                   optimizer_step_min=min(steps) if steps else None,
                   optimizer_step_max=max(steps) if steps else None,
                   learning_rates=[g['lr'] for g in opt.param_groups],
                   max_epochs=trainer.max_epochs)
        if trainer.global_step and not steps:
            raise RuntimeError('Resumed checkpoint is missing optimizer state')
        if trainer.is_global_zero:
            (Path(trainer.default_root_dir) / 'resume-state.json').write_text(json.dumps(row, indent=2))
            print('RESUME_STATE ' + json.dumps(row), flush=True)

    def on_train_epoch_start(self, trainer, module):
        self.epoch_start = time.monotonic()
        self.epoch_start_step = trainer.global_step
        self.validation_seconds = 0.0
        self.validation_start = None

    def on_validation_start(self, trainer, module):
        if not trainer.sanity_checking and self.epoch_start is not None:
            self.validation_start = time.monotonic()

    def on_validation_end(self, trainer, module):
        if self.validation_start is not None:
            self.validation_seconds += time.monotonic() - self.validation_start
            self.validation_start = None

    def on_train_epoch_end(self, trainer, module):
        elapsed = time.monotonic() - self.epoch_start
        if trainer.is_global_zero:
            row = dict(
                epoch=trainer.current_epoch + 1,
                optimizer_steps=trainer.global_step - self.epoch_start_step,
                training_seconds=max(0.0, elapsed - self.validation_seconds),
                validation_seconds=self.validation_seconds,
                epoch_wall_seconds=elapsed,
                epoch_allocated_gpu_hours=trainer.world_size * elapsed / 3600,
            )
            with (Path(trainer.default_root_dir) / 'epoch-times.jsonl').open('a') as out:
                out.write(json.dumps(row) + '\n')
            print('EPOCH_TIMING ' + json.dumps(row), flush=True)
        self.epoch_start = None

    def on_before_optimizer_step(self, trainer, module, optimizer):
        norms = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
        norm = torch.stack(norms).norm()
        if not torch.isfinite(norm):
            raise FloatingPointError(f'Nonfinite gradient at step {trainer.global_step}')
        if trainer.global_step == 0 and norm.item() == 0:
            raise RuntimeError('No nonzero training gradients')
        self.grad_norm = float(norm)

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        loss = outputs['loss'].detach()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at step {trainer.global_step}')
        if trainer.global_step <= self.resume_step + 5 or trainer.global_step % 10 == 0:
            row = dict(time_unix=time.time(), rank=trainer.global_rank, epoch=trainer.current_epoch,
                global_step=trainer.global_step, batch_idx=batch_idx, loss=float(loss), grad_norm=self.grad_norm,
                allocated_mib=torch.cuda.memory_allocated()/2**20,
                reserved_mib=torch.cuda.memory_reserved()/2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                elapsed_seconds=time.monotonic()-self.start,
                losses={k: float(v.detach()) for k, v in trainer.callback_metrics.items()
                        if torch.is_tensor(v) and v.numel() == 1 and k.startswith('train/')})
            with self.path.open('a') as out:
                out.write(json.dumps(row) + '\n')
            print(f'TRAIN_HEALTH rank={trainer.global_rank} step={trainer.global_step} loss={float(loss):.5f} grad={self.grad_norm:.5f} peak_MiB={row["peak_allocated_mib"]:.0f}', flush=True)
        if trainer.global_step >= 10 and not self.startup_checkpoint_saved:
            self.startup_checkpoint_saved = True
            # Every rank participates, as required by Lightning checkpoint IO.
            trainer.save_checkpoint(str(Path(trainer.default_root_dir) / 'checkpoints/startup.ckpt'))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--index', type=Path)
    p.add_argument('--frame-cache', default='', help='Indexed raw frames built with build_frame_cache.py')
    p.add_argument('--legacy-scoring', action='store_true', help='Use the original two complete scoring passes')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--simulator-workers', type=int, default=8)
    p.add_argument('--target-ema', type=float, default=None, help='Override EMA; default preserves the former global-batch-32 sample decay')
    p.add_argument('--no-overlap-simulation', action='store_true')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--accumulate', type=int, default=1)
    p.add_argument('--max-steps', type=int, default=-1)
    p.add_argument('--stage', type=int, choices=[1, 2], default=1)
    p.add_argument('--semantic-labels', default='')
    p.add_argument('--init-checkpoint', default='')
    p.add_argument('--resume', default=None)
    p.add_argument('--debug', action='store_true', help='Explicit short real-data integration run, never a full experiment')
    args = p.parse_args()
    repo = args.repo_root.resolve()
    os.chdir(repo / 'navsim_v2')
    os.environ.setdefault('NUPLAN_MAPS_ROOT', str(args.data_root / 'maps'))
    os.environ.setdefault('NUPLAN_MAP_VERSION', 'nuplan-maps-v1.0')
    os.environ.setdefault('NAVSIM_EXP_ROOT', str(repo / 'exp'))
    # NAVSIM captures NUPLAN_MAPS_ROOT at import time.
    from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
    from navsim.agents.sawm_jepa.sawm_jepa_agent import SAWMJEPAAgent
    from navsim.agents.sawm_jepa.streaming_dataset import SAWMStreamingDataset
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    pl.seed_everything(0, workers=True)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(2)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    effective_batch = args.batch_size * 2 * args.accumulate
    target_ema = args.target_ema if args.target_ema is not None else 0.996 ** (effective_batch / 32)
    if not 0 <= target_ema < 1:
        raise ValueError('target-ema must lie in [0, 1)')
    config = SAWMJEPAConfig(target_ema=target_ema, overlap_simulation=not args.no_overlap_simulation, enable_vlm=args.stage == 2,
        optimized_scoring=not args.legacy_scoring, frame_cache_dir=args.frame_cache,
        semantic_label_dir=args.semantic_labels,
        vlm_model_name=str(repo / 'weights/Qwen2.5-VL-3B-Instruct'),
        vjepa_checkpoint=str(repo / 'exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt'),
        metric_cache_path=str(args.data_root / 'Drive-JEPA-cache/train_metric_cache_v2_pruned'),
        simulator_workers=args.simulator_workers)
    if args.stage == 2 and not args.semantic_labels:
        raise ValueError('Stage 2 requires offline semantic labels; Stage 1 has no VLM loss')
    index = args.index or args.data_root / 'indexes/navtrain.json'
    if not args.debug:
        ready = args.data_root / 'manifests/training_ready.json'
        if not ready.is_file() or not json.loads(ready.read_text())['complete']:
            raise RuntimeError('Full training requires a successful image/metric/anchor coverage audit')
        if hashlib.sha256(index.read_bytes()).hexdigest() != json.loads(ready.read_text()).get('index_sha256'):
            raise RuntimeError('Training index does not match the audited full official split')
    train = SAWMStreamingDataset(args.data_root, index, 'train', config)
    val = SAWMStreamingDataset(args.data_root, index, 'val', config)
    agent = SAWMJEPAAgent(config, lr=1e-4, checkpoint_path=args.init_checkpoint)
    module = AgentLightningModule(agent)
    dl = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
              persistent_workers=args.workers > 0, worker_init_fn=init_data_worker)
    if args.workers:
        dl.update(prefetch_factor=2, multiprocessing_context='spawn')
    train_dl = DataLoader(train, shuffle=True, drop_last=True, **dl)
    val_dl = DataLoader(val, shuffle=False, drop_last=False, **dl)
    print(f'DATASET train={len(train)} val={len(val)} stage={args.stage} debug={args.debug}', flush=True)
    if int(os.getenv('RANK', '0')) == 0:
        (args.run_dir / 'source-index.json').write_bytes(index.read_bytes())
        (args.run_dir / 'run-config.json').write_text(json.dumps(dict(
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            model=asdict(config), train_samples=len(train), val_samples=len(val),
            torch=torch.__version__, cuda=torch.version.cuda), default=str, indent=2))
    callbacks = agent.get_training_callbacks() + [TrainingAudit(), LearningRateMonitor(logging_interval='step'),
        ModelCheckpoint(dirpath=args.run_dir / 'checkpoints', filename='latest-{epoch}-{step}',
                        every_n_train_steps=100, save_top_k=1, save_last=True),
        ModelCheckpoint(dirpath=args.run_dir / 'checkpoints', filename='best-{epoch}-{step}',
                        monitor='val/score_epoch', mode='max', save_top_k=1)]
    trainer = pl.Trainer(accelerator='gpu', devices=2, precision='bf16-mixed',
        strategy=DDPStrategy(find_unused_parameters=True), max_epochs=args.epochs,
        max_steps=args.max_steps, accumulate_grad_batches=args.accumulate,
        gradient_clip_val=1.0, num_sanity_val_steps=1,
        limit_val_batches=2 if args.debug else 1.0,
        enable_progress_bar=False, log_every_n_steps=1 if args.debug else 10,
        default_root_dir=str(args.run_dir), callbacks=callbacks,
        logger=CSVLogger(str(args.run_dir), name='metrics', version='0', flush_logs_every_n_steps=10))
    trainer.fit(module, train_dl, val_dl, ckpt_path=args.resume)
    trainer.save_checkpoint(str(args.run_dir / 'checkpoints/final.ckpt'))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
