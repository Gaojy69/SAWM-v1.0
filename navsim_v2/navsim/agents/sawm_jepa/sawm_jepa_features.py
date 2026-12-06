"""No future observations enter inference features. Targets carry future pairs.
Semantic .npz labels are offline annotations; absence is an error in Stage 2.
"""
from pathlib import Path
import cv2
import numpy as np
import torch
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder


def front_image(camera):
    if camera.image is None:
        raise ValueError('Missing front image: cache with cam_f0=True to load future frames')
    im=camera.image
    cropped=im[28:-28]
    image=torch.from_numpy(cv2.resize(cropped,(512,256)).copy()).permute(2,0,1).float()/255
    r=np.linalg.inv(camera.sensor2lidar_rotation)
    t=camera.sensor2lidar_translation @ r.T
    rt=np.eye(4); rt[:3,:3]=r.T; rt[3,:3]=-t
    intrinsic=np.eye(4); intrinsic[:3,:3]=camera.intrinsics
    affine=np.eye(4); affine[0,0]=512/im.shape[1]; affine[1,1]=256/cropped.shape[0]; affine[1,2]=-28*256/cropped.shape[0]
    return image,torch.tensor(affine @ intrinsic @ rt.T,dtype=torch.float32)


class SAWMJEPAFeatureBuilder(AbstractFeatureBuilder):
    def __init__(self,config): self._config=config
    def get_unique_name(self): return 'sawm_feature_v1'
    def compute_features(self,agent_input):
        im1,cal=front_image(agent_input.cameras[-1].cam_f0)
        im2,_=front_image(agent_input.cameras[-2].cam_f0)
        statuses=[torch.tensor(np.concatenate([e.ego_pose,e.ego_velocity,e.ego_acceleration,e.driving_command]),dtype=torch.float32) for e in agent_input.ego_statuses if e is not None]
        command=agent_input.ego_statuses[-1].driving_command
        # NAVSIM command vector is retained verbatim; no guessed class ordering.
        instruction=getattr(agent_input,'instruction',None) or 'Follow the navigation command vector: '+str(np.asarray(command).tolist())
        return dict(camera_feature_1=im1,camera_feature_2=im2,ego_status=torch.stack(statuses),
                    lidar2img=cal[None],img_shape=torch.tensor([[256.,512.,3.]]),L_t=instruction)


class SAWMJEPATargetBuilder(AbstractTargetBuilder):
    def __init__(self,config): self._config=config
    def get_unique_name(self): return 'sawm_target_v1_sem' if self._config.enable_vlm else 'sawm_target_v1'
    def compute_targets(self,scene):
        token=scene.scene_metadata.initial_token
        out={'trajectory':torch.tensor(scene.get_future_trajectory(num_trajectory_frames=8).poses,dtype=torch.float32),'token':token}
        if self._config.fact_loss_weight:
            cache=Path(self._config.future_cache_dir)/f'{token}.npz' if self._config.future_cache_dir else None
            if cache is not None:
                with np.load(cache,allow_pickle=False) as data:
                    # Cache frozen image features, NOT stale trainable-projector latents.
                    out['future_img_features']=torch.from_numpy(data['future_img_features'].copy())
                    out['future_lidar2img']=torch.from_numpy(data['future_lidar2img'].copy())
            else:
                now=scene.scene_metadata.num_history_frames-1
                pairs=[]; calibrations=[]
                for step in (1,2,4,6,8):
                    im,cal=front_image(scene.frames[now+step].cameras.cam_f0)
                    prev,_=front_image(scene.frames[now+step-1].cameras.cam_f0)
                    pairs.append(torch.stack([prev,im])); calibrations.append(cal)
                out['future_camera_pairs']=torch.stack(pairs)
                out['future_lidar2img']=torch.stack(calibrations)
        if self._config.enable_vlm:
            if not self._config.semantic_label_dir:
                raise ValueError('Stage 2 requires semantic_label_dir with reviewed offline labels')
            with np.load(Path(self._config.semantic_label_dir)/f'{token}.npz',allow_pickle=False) as data:
                attrs=torch.tensor(data['sem_attr_labels'],dtype=torch.float32)
                if attrs.shape!=(self._config.num_sem_attrs,) or not torch.isfinite(attrs).all() or ((attrs<0)|(attrs>1)).any():
                    raise ValueError(f'Invalid semantic labels for {token}')
                out['sem_attr_labels']=attrs
                # -1 unknown, 0 straight, 1 left, 2 right, 3 stop/yield.
                intent=int(data['semantic_intent'])
                if intent not in (-1,0,1,2,3): raise ValueError(f'Invalid intent for {token}')
                out['semantic_intent']=torch.tensor(intent)
        return out
