"""Isolated real-data DDP timing; never modifies or saves production checkpoints."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
import types
import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from itertools import islice
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy


def sync():
    torch.cuda.synchronize()


def init_worker(worker_id):
    import cv2
    cv2.setNumThreads(int(os.environ['SAWM_BENCH_CV_THREADS']))
    from lightning_fabric.utilities.seed import pl_worker_init_function
    pl_worker_init_function(worker_id, rank=int(os.environ.get('RANK', '0')))


class BoundedDistributedSampler(DistributedSampler):
    """Finish the sampled epoch naturally while retaining the original first batches."""
    def __init__(self, dataset, sample_limit):
        super().__init__(dataset, num_replicas=2, rank=int(os.environ['RANK']), shuffle=True, seed=0)
        self.sample_limit = sample_limit

    def __iter__(self):
        return islice(super().__iter__(), self.sample_limit)

    def __len__(self):
        return self.sample_limit


class Timings:
    def __init__(self):
        self.row = {}
        self.rows = []
        self.last_end = None

    def wrap(self, obj, method, key):
        original = getattr(obj, method)
        def timed(*args, **kwargs):
            sync(); start = time.perf_counter()
            result = original(*args, **kwargs)
            sync()
            self.row[key] = self.row.get(key, 0.) + time.perf_counter() - start
            if key == 'simulator_s': self.row['simulator_calls'] = self.row.get('simulator_calls', 0) + 1
            return result
        setattr(obj, method, timed)


class TimedAdamW(torch.optim.AdamW):
    def step(self, closure=None):
        # Match AdamW's closure semantics, but time only the actual update.
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        sync(); start = time.perf_counter()
        super().step()
        sync()
        self.timings.row['optimizer_s'] = time.perf_counter() - start
        return loss


class Audit(Callback):
    def __init__(self, timings, root):
        self.t = timings
        self.root = root

    def on_train_start(self, trainer, module):
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        sync(); now = time.perf_counter()
        self.t.row = dict(step=trainer.global_step + 1, data_wait_transfer_s=0. if self.t.last_end is None else now-self.t.last_end)
        self.start = now

    def on_before_backward(self, trainer, module, loss):
        sync(); self.backward_start = time.perf_counter()

    def on_after_backward(self, trainer, module):
        sync(); self.t.row['backward_ddp_s'] = time.perf_counter()-self.backward_start

    def on_before_optimizer_step(self, trainer, module, optimizer):
        norm = torch.stack([p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]).norm()
        if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
        self.t.row['gradient_norm'] = float(norm)

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        sync(); end = time.perf_counter()
        loss = float(outputs['loss'])
        if not np.isfinite(loss): raise FloatingPointError('Nonfinite loss')
        self.t.row.update(loss=loss, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            step_s=end-self.start+self.t.row['data_wait_transfer_s'])
        row = self.t.row.copy()
        self.t.rows.append(row)
        with (self.root / f'rank{trainer.global_rank}-timings.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print('BENCH_HEALTH',trainer.global_rank,json.dumps(row),flush=True)
        self.t.last_end = time.perf_counter()


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--checkpoint', default='/data/liulk/gaojy/SAWM-runs/stage1-gpu45-20261209-041506/checkpoints/startup.ckpt')
    p.add_argument('--batch-size',type=int,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--sim-workers',type=int,default=4)
    p.add_argument('--no-overlap',action='store_true')
    p.add_argument('--optimized',action='store_true')
    p.add_argument('--frame-cache', default='')
    p.add_argument('--cv-threads',type=int,default=None)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--warmup',type=int,default=3)
    a=p.parse_args()
    root=Path('/home/liulk/gaojy/SAWM');data=Path('/data/liulk/gaojy/SAWM')
    os.chdir(root/'navsim_v2')
    os.environ.setdefault('NUPLAN_MAPS_ROOT',str(data/'maps'))
    os.environ.setdefault('NUPLAN_MAP_VERSION','nuplan-maps-v1.0')
    os.environ.setdefault('NAVSIM_EXP_ROOT',str(root/'exp'))
    if a.cv_threads is not None:
        os.environ['SAWM_BENCH_CV_THREADS']=str(a.cv_threads)
        import cv2
        cv2.setNumThreads(a.cv_threads)
    from navsim.agents.sawm_jepa.sawm_jepa_agent import SAWMJEPAAgent
    from navsim.agents.sawm_jepa.sawm_jepa_config import SAWMJEPAConfig
    from navsim.agents.sawm_jepa.streaming_dataset import SAWMStreamingDataset
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    pl.seed_everything(0,workers=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    a.run_dir.mkdir(parents=True,exist_ok=True)
    config=SAWMJEPAConfig(overlap_simulation=not a.no_overlap,enable_vlm=False,vjepa_checkpoint=str(root/'exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt'),
        metric_cache_path=str(data/'Drive-JEPA-cache/train_metric_cache_v2_pruned'),simulator_workers=a.sim_workers)
    config.optimized_scoring=a.optimized
    config.frame_cache_dir=a.frame_cache
    agent=SAWMJEPAAgent(config,lr=1e-4,checkpoint_path=a.checkpoint)
    module=AgentLightningModule(agent)
    timings=Timings()
    timings.wrap(agent,'forward','forward_s')
    timings.wrap(agent,'compute_loss','loss_total_s')
    timings.wrap(agent,'compute_score','simulator_s')
    timings.wrap(agent,'submit_scores','score_submit_s')
    timings.wrap(agent,'resolve_scores','score_wait_s')
    if a.optimized:
        timings.wrap(agent,'submit_training_scores','score_submit_s')
        timings.wrap(agent,'resolve_training_scores','score_wait_s')
    timings.wrap(agent._pad_model,'encode_future_targets','future_encoder_s')
    original_optimizer=agent.get_optimizers()
    defaults={k:v for k,v in original_optimizer.defaults.items() if k!='decoupled_weight_decay'}
    optimizer=TimedAdamW(original_optimizer.param_groups,**defaults)
    optimizer.timings=timings
    agent.get_optimizers=lambda:optimizer
    ds=SAWMStreamingDataset(data,data/'indexes/navtrain.json','train',config)
    sampler=BoundedDistributedSampler(ds, (a.warmup+a.steps)*a.batch_size)
    dl=DataLoader(ds,batch_size=a.batch_size,num_workers=a.workers,sampler=sampler,drop_last=True,
        pin_memory=True,persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn',
        worker_init_fn=init_worker if a.cv_threads is not None else None)
    trainer=pl.Trainer(accelerator='gpu',devices=2,precision='bf16-mixed',
        strategy=DDPStrategy(find_unused_parameters=True),max_epochs=1,max_steps=a.warmup+a.steps,
        gradient_clip_val=1.,accumulate_grad_batches=1,num_sanity_val_steps=0,limit_val_batches=0,
        enable_checkpointing=False,enable_progress_bar=False,log_every_n_steps=10,
        callbacks=agent.get_training_callbacks()+[Audit(timings,a.run_dir)],
        logger=CSVLogger(str(a.run_dir),name='metrics',version='0'),default_root_dir=str(a.run_dir))
    trainer.fit(module,dl)
    rows=timings.rows[a.warmup:]
    gathered=[None]*2
    torch.distributed.all_gather_object(gathered,rows)
    if trainer.is_global_zero:
        keys=['step_s','data_wait_transfer_s','forward_s','loss_total_s','simulator_s','future_encoder_s','backward_ddp_s','optimizer_s','score_submit_s','score_wait_s']
        rank_means=[{k:sum(r.get(k,0.) for r in rs)/len(rs) for k in keys} for rs in gathered]
        elapsed=max(sum(r['step_s'] for r in rs) for rs in gathered)
        dimensions=Counter()
        parameters=[]
        for name,v in agent.named_parameters():
            if v.requires_grad:
                dimensions[str(v.ndim)]+=v.numel()
                parameters.append(dict(name=name,shape=list(v.shape),numel=v.numel()))
        result=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            measured_steps=len(rows),global_samples=len(rows)*a.batch_size*2,
            global_samples_per_second=len(rows)*a.batch_size*2/elapsed,
            rank_mean_seconds=rank_means,
            peak_allocated_mib=max(r['peak_allocated_mib'] for rs in gathered for r in rs),
            peak_reserved_mib=max(r['peak_reserved_mib'] for rs in gathered for r in rs),
            trainable_parameter_elements_by_ndim=dimensions,
            trainable_parameters=parameters,
            caveats=['Short warmed-up benchmark; validation/checkpoint IO excluded.',
                'Synchronized phase timers add overhead; elapsed includes real data and real simulations.',
                'Weights loaded from the same Stage 1 checkpoint, fresh AdamW state per experiment; no weights saved.'])
        (a.run_dir/'benchmark-summary.json').write_text(json.dumps(result,indent=2))
        print('BENCH_COMPLETE',json.dumps({k:v for k,v in result.items() if k!='trainable_parameters'}),flush=True)
    agent.persistent_pool.shutdown(wait=True)
    torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
