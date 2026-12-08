"""Run training and record sampled GPU resources until its process exits (no agent needed)."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--interval', type=float, default=5)
    p.add_argument('--gpu-ids', required=True, help='Comma-separated physical nvidia-smi indexes')
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command and args.command[0] == '--' else args.command
    if not command:
        p.error('a training command is required')
    selected = args.gpu_ids.split(',')
    if len(set(selected)) != 2 or any(not gpu.isdigit() for gpu in selected):
        p.error('specify two different physical GPU indexes')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log = (args.run_dir / 'train.log').open('a', buffering=1)
    start, last = time.monotonic(), time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (args.run_dir / 'train.pid').write_text(str(child.pid) + '\n')
    (args.run_dir / 'monitor.pid').write_text(str(os.getpid()) + '\n')
    (args.run_dir / 'command.json').write_text(json.dumps(command, indent=2))
    def stop(*_):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    stats, samples, previous_util = {}, 0, {}
    raw = (args.run_dir / 'gpu.csv').open('a', buffering=1)
    writer = csv.writer(raw)
    writer.writerow(['utc', 'elapsed_s', 'gpu', 'memory_used_mib', 'memory_total_mib',
        'gpu_util_percent', 'memory_util_percent', 'temperature_c', 'power_w'])
    query = ['nvidia-smi', '--id=' + args.gpu_ids, '--query-gpu=index,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw', '--format=csv,noheader,nounits']
    while True:
        now = time.monotonic()
        dt = now - last
        last = now
        timestamp = datetime.now(timezone.utc).isoformat()
        try:
            rows = subprocess.check_output(query, text=True, timeout=10).strip().splitlines()
            for line in rows:
                values = [v.strip() for v in line.split(',')]
                gpu = values[0]
                memory, total, util, mem_util, temp, power = map(float, values[1:])
                writer.writerow([timestamp, now-start, gpu, *values[1:]])
                s = stats.setdefault(gpu, dict(peak_memory_mib=0, peak_utilization_percent=0,
                    busy_gpu_hours=0, utilization_time_integral=0, power_wh=0))
                s['peak_memory_mib'] = max(s['peak_memory_mib'], memory)
                s['peak_utilization_percent'] = max(s['peak_utilization_percent'], util)
                if gpu in previous_util:
                    avg_util = (previous_util[gpu] + util) / 2
                    s['utilization_time_integral'] += avg_util * dt
                    s['busy_gpu_hours'] += avg_util / 100 * dt / 3600
                    s['power_wh'] += power * dt / 3600
                previous_util[gpu] = util
                s['mean_utilization_percent'] = s['utilization_time_integral'] / max(now-start, 1e-6)
            samples += 1
        except Exception as exc:
            with (args.run_dir / 'monitor-errors.log').open('a') as out:
                out.write(f'{timestamp} {exc}\n')
        code = child.poll()
        summary = dict(status='running' if code is None else 'completed' if code == 0 else 'failed',
            exit_code=code, started_utc=started_utc, updated_utc=timestamp,
            elapsed_hours=(now-start)/3600, allocated_gpu_hours=len(selected)*(now-start)/3600,
            busy_gpu_hours=sum(s['busy_gpu_hours'] for s in stats.values()),
            sampling_interval_seconds=args.interval, samples=samples, physical_gpu_ids=selected, gpus=stats,
            definitions={'allocated_gpu_hours':'number of selected GPUs times launcher wall hours (including validation/startup)',
                         'busy_gpu_hours':'sampled GPU utilization integral; approximate, not billing hours',
                         'peaks':'nvidia-smi peaks sampled every interval; PyTorch allocation peaks logged separately'})
        temp_path = args.run_dir / 'resource-summary.json.tmp'
        temp_path.write_text(json.dumps(summary, indent=2))
        temp_path.replace(args.run_dir / 'resource-summary.json')
        if code is not None:
            break
        time.sleep(args.interval)
    raw.close()
    log.close()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
