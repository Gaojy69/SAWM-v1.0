"""Decode original JPEGs on demand; optionally seek only the required indexed frames."""
from collections import OrderedDict
import json
import pickle
from pathlib import Path
import torch
from navsim.common.dataclasses import Scene, SensorConfig
from .sawm_jepa_features import SAWMJEPAFeatureBuilder, SAWMJEPATargetBuilder


class SAWMStreamingDataset(torch.utils.data.Dataset):
    def __init__(self, data_root, index_path, role, config, max_cached_logs=4):
        self.root = Path(data_root)
        index = json.loads(Path(index_path).read_text())
        self.records = [r for r in index['records'] if r['role'] == role]
        self.split, self.history, self.future = index['split'], index['history'], index['future']
        self.feature_builder = SAWMJEPAFeatureBuilder(config)
        self.target_builder = SAWMJEPATargetBuilder(config)
        self.sensor_config = SensorConfig(cam_f0=True, cam_l0=[], cam_l1=[], cam_l2=[],
            cam_r0=[], cam_r1=[], cam_r2=[], cam_b0=[], lidar_pc=[])
        self.frame_cache = Path(config.frame_cache_dir) if config.frame_cache_dir else None
        self.max_cached_logs = max_cached_logs
        self._logs = OrderedDict()
        if not self.records:
            raise ValueError(f'No {role} scenes in {index_path}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        log = r['log']
        if self.frame_cache is not None:
            if log not in self._logs:
                folder = self.frame_cache / self.split
                info = json.loads((folder / (log + '.json')).read_text())
                source = self.root / 'navsim_logs' / self.split / (log + '.pkl')
                stat = source.stat()
                if stat.st_size != info['source_size'] or stat.st_mtime_ns != info['source_mtime_ns']:
                    raise ValueError(f'Stale frame index for {log}')
                self._logs[log] = info['offsets']
                if len(self._logs) > self.max_cached_logs:
                    self._logs.popitem(last=False)
            self._logs.move_to_end(log)
            offsets = self._logs[log]
            start, end = r['start'], r['start'] + self.history + self.future
            with (self.frame_cache / self.split / (log + '.frames')).open('rb') as src:
                src.seek(offsets[start])
                block = src.read(offsets[end] - offsets[start])
            frames = [pickle.loads(block[offsets[i] - offsets[start]:offsets[i+1] - offsets[start]])
                      for i in range(start, end)]
        else:
            frames = self._raw_frames(log, r['start'])
        assert frames[self.history - 1]['token'] == r['token']
        scene = Scene.from_scene_dict_list(frames, self.root / 'sensor_blobs',
                                          self.history, self.future, self.sensor_config)
        return (self.feature_builder.compute_features(scene.get_agent_input()),
                self.target_builder.compute_targets(scene))

    def _raw_frames(self, log, start):
        if log not in self._logs:
            with (self.root / 'navsim_logs' / self.split / (log + '.pkl')).open('rb') as src:
                self._logs[log] = pickle.load(src)
            if len(self._logs) > self.max_cached_logs:
                self._logs.popitem(last=False)
        self._logs.move_to_end(log)
        return self._logs[log][start:start + self.history + self.future]

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_logs'] = OrderedDict()
        return state
