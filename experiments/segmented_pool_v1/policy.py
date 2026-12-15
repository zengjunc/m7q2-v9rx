"""仅依赖VO和预测粒子分布的视觉更新策略，不读取RGB、深度或当前GT标签。"""
import math
import numpy as np


class ObservationPolicy:
    """输入策略名与固定阈值，逐帧输出是否进行视觉观测以及触发原因。"""

    def __init__(self, mode, config):
        """输入every/fixed2/adaptive及阈值字典，建立无随机状态的时序策略。"""
        if mode not in ('every','fixed2','adaptive'):
            raise ValueError('Unknown observation policy')
        self.mode=mode;self.config=dict(config)
        self.last_observation=None;self.last_index=-1
        self.travel=0.;self.turn=0.;self.calls=0
        if min(config['distance_m'],config['yaw_deg'],config['max_gap_frames'],config['sigma_m'])<=0 or not 0<config['ess_fraction']<=1:
            raise ValueError('Invalid causal observation thresholds')

    def decide(self,index,action,positions,weights):
        """输入递增帧号、VO增量和预测粒子；输出更新标记、原因、间隔和观测前统计。"""
        if index!=self.last_index+1:raise ValueError('Frames must be consecutive from zero')
        action=np.asarray(action,dtype=float);positions=np.asarray(positions,dtype=float);weights=np.asarray(weights,dtype=float)
        if action.shape!=(3,) or positions.ndim!=2 or positions.shape[1]!=3 or weights.shape!=(len(positions),) or len(weights)==0:
            raise ValueError('Invalid sensor/particle dimensions')
        if not np.isfinite(action).all() or not np.isfinite(positions).all() or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
            raise ValueError('Invalid causal motion/belief values')
        self.last_index=index
        weights=weights/weights.sum()
        mean=(positions[:,:2]*weights[:,None]).sum(0)
        sigma=float(np.sqrt(((positions[:,:2]-mean)**2*weights[:,None]).sum()))
        ess=float(1./np.sum(weights**2))/len(weights)
        if index:
            self.travel+=float(np.linalg.norm(action[:2]));self.turn+=float(abs(action[2]))
        age=0 if self.last_observation is None else index-self.last_observation
        if self.last_observation is None:reason='initialize'
        elif self.mode=='every':reason='every_frame'
        elif self.mode=='fixed2':reason='fixed_interval' if age>=2 else 'skip'
        elif age>=self.config['max_gap_frames']:reason='maximum_gap'
        elif self.travel>=self.config['distance_m']:reason='translation'
        elif self.turn>=math.radians(self.config['yaw_deg']):reason='rotation'
        elif sigma>=self.config['sigma_m']:reason='spread'
        elif ess<=self.config['ess_fraction']:reason='low_ess'
        else:reason='skip'
        observe=reason!='skip'
        result=dict(observation_used=observe,observation_trigger=reason,observation_gap_before=age,
                    scheduled_travel_m=self.travel,scheduled_turn_rad=self.turn,
                    predicted_sigma_xy_m=sigma,predicted_ess_fraction=ess)
        if observe:
            self.last_observation=index;self.travel=0.;self.turn=0.;self.calls+=1
        result['observation_age_frames']=index-self.last_observation
        return result
