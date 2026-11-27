"""TQC with a behaviour-cloning regulariser on the actor (TD3+BC style).

Plain RL fine-tuning of a cloned actor collapsed from 112 to 30 clean
episodes within 100k steps on 2026-10-16: the critic's gradient moved the
actor off the demonstrated behaviour faster than the critic could value the
new behaviour. Following Fujimoto & Gu (2021), the actor loss becomes

    L = -lambda * Q(s, pi(s)) / mean|Q|  +  bc_weight * || pi(s) - pi_teacher(s) ||^2

where pi_teacher is a frozen copy of the cloned actor. The Q term is
normalised by its own batch scale so bc_weight has a stable meaning. RL can
improve the policy where the critic is confident; it cannot wander.
"""

from __future__ import annotations

import copy

import numpy as np
import torch as th
from sb3_contrib import TQC
from sb3_contrib.common.utils import quantile_huber_loss
from stable_baselines3.common.utils import polyak_update


class TQCBC(TQC):
    def __init__(self, *args, bc_weight: float = 2.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.bc_weight = float(bc_weight)
        self.teacher = None

    def set_teacher_from_actor(self):
        """Freeze a copy of the current actor as the behaviour target."""
        self.teacher = copy.deepcopy(self.actor).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["teacher"]

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs, actor_losses, critic_losses, bc_losses = [], [], [], [], []
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if getattr(replay_data, "discounts", None) is not None else self.gamma
            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_quantiles = self.critic_target(replay_data.next_observations, next_actions)
                n_target_quantiles = self.critic.quantiles_total - self.top_quantiles_to_drop_per_net * self.critic.n_critics
                next_quantiles, _ = th.sort(next_quantiles.reshape(batch_size, -1))
                next_quantiles = next_quantiles[:, :n_target_quantiles]
                target_quantiles = next_quantiles - ent_coef * next_log_prob.reshape(-1, 1)
                target_quantiles = replay_data.rewards + (1 - replay_data.dones) * discounts * target_quantiles
                target_quantiles.unsqueeze_(dim=1)

            current_quantiles = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = quantile_huber_loss(current_quantiles, target_quantiles, sum_over_quantiles=False)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # actor: normalised Q term + behaviour-cloning term toward the frozen teacher
            qf_pi = self.critic(replay_data.observations, actions_pi).mean(dim=2).mean(dim=1, keepdim=True)
            q_scale = qf_pi.abs().mean().detach().clamp_min(1e-3)
            actor_loss = (ent_coef * log_prob - qf_pi / q_scale).mean()
            labels = getattr(replay_data, "teacher_actions", None)
            if self.bc_weight > 0 and (labels is not None or self.teacher is not None):
                mean_pi = self.actor(replay_data.observations, deterministic=True)
                if labels is not None:
                    a_teacher, present = labels[:, :-1], labels[:, -1:]
                    bc = ((present * (mean_pi - a_teacher) ** 2).sum(dim=1)).sum() / present.sum().clamp_min(1.0)
                else:
                    with th.no_grad():
                        a_teacher = self.teacher(replay_data.observations, deterministic=True)
                    bc = ((mean_pi - a_teacher) ** 2).sum(dim=1).mean()
                actor_loss = actor_loss + self.bc_weight * bc
                bc_losses.append(bc.item())
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if bc_losses:
            self.logger.record("train/bc_loss", np.mean(bc_losses))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
