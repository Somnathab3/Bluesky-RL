"""TQC with a cost critic and an adaptive Lagrange multiplier.

Solves

    maximise  E[sum r]   subject to   E[sum c] <= budget

via the saddle point

    actor loss = ent_coef*log_pi - Q_r(s,a) + lambda * Q_c(s,a)
    lambda    <- max(0, lambda + lr_lambda * (measured_cost - budget))

The point is that ``lambda`` is LEARNED. The current reward is a hand-weighted
sum in which the component audit measured ``progress`` at about 60% of total
reward mass and predictive safety under 1%; the A/B/C reward ablation tried to
fix that ratio by hand and did not beat the protected baseline. A multiplier
that rises while the constraint is violated and decays when it is satisfied
finds the ratio instead of guessing it.

Warm-start story:
  * actor          -- loads from the C4 checkpoint unchanged
  * reward critic  -- loads unchanged
  * cost critic    -- NEW, random init; pre-train it offline before enabling
    lambda, or the multiplier pushes against noise (the usual failure mode)
  * lambda         -- starts at ``init_lambda`` (0.0 by default)

Nothing here changes the observation space or the action mapping, so the
deployed artefact is still an ordinary TQC actor.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch as th
from torch.nn import functional as F

from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.utils import polyak_update
from sb3_contrib.common.utils import quantile_huber_loss
from sb3_contrib import TQC


class CostReplayBuffer(DictReplayBuffer):
    """Replay buffer that also stores the per-step constraint cost.

    Subclasses DictReplayBuffer because the competition observation is a
    ``spaces.Dict``; the flat ReplayBuffer cannot allocate for it.

    SB3 hands ``infos`` to ``add``, so the cost written by
    ``competition_agent.safety.wrapper.CostEnv`` rides along with no change to
    the collection loop.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        pos = self.pos  # super().add advances self.pos, so capture it first
        self.costs[pos] = np.array(
            [float(i.get("cost", 0.0)) for i in infos], dtype=np.float32)
        super().add(obs, next_obs, action, reward, done, infos)

    def sample_with_cost(self, batch_size: int, env=None):
        upper = self.buffer_size if self.full else self.pos
        batch_inds = np.random.randint(0, upper, size=batch_size)
        samples = self._get_samples(batch_inds, env=env)
        env_inds = np.zeros(batch_size, dtype=int) if self.n_envs == 1 else \
            np.random.randint(0, self.n_envs, size=batch_size)
        costs = th.as_tensor(
            self.costs[batch_inds, env_inds], device=self.device).reshape(-1, 1)
        return samples, costs


class LagrangianTQC(TQC):
    """TQC + cost critic + adaptive multiplier.

    Parameters
    ----------
    cost_budget : float
        Per-step cost allowance. The constraint is enforced against the running
        mean of *episode* cost divided by episode length, so this is directly
        comparable to the per-step costs the wrapper emits.
    lambda_lr : float
        Step size for the multiplier. Keep it well below the policy learning
        rate; the multiplier should move on a slower timescale than the actor.
    lambda_max : float
        Hard cap. Prevents a diverging multiplier from collapsing the policy
        into refusing to fly.
    cost_critic_only : bool
        If True, freeze actor and reward critic and train ONLY the cost critic.
        This is the offline pre-training mode.
    """

    def __init__(self, *args,
                 cost_budget: float = 0.02,
                 lambda_lr: float = 1e-4,
                 lambda_max: float = 50.0,
                 init_lambda: float = 0.0,
                 cost_gamma: float = 0.99,
                 cost_critic_only: bool = False,
                 **kwargs):
        kwargs.setdefault("replay_buffer_class", CostReplayBuffer)
        super().__init__(*args, **kwargs)
        self.cost_budget = float(cost_budget)
        self.lambda_lr = float(lambda_lr)
        self.lambda_max = float(lambda_max)
        self.cost_gamma = float(cost_gamma)
        self.cost_critic_only = bool(cost_critic_only)

        # Kept as a plain attribute whose NAME MATCHES the constructor kwarg.
        # BaseAlgorithm.load constructs without our kwargs and then does
        # __dict__.update(kwargs), so only same-named attributes survive;
        # "_lambda" would be silently left at its default. _setup_model applies
        # this back onto _lambda for both the fresh and the load path.
        self.init_lambda = float(init_lambda)
        self._lambda = float(init_lambda)
        self._episode_costs = deque(maxlen=50)
        # NOTE: the cost critic is built in _setup_model, not here. Under
        # BaseAlgorithm.load the model is constructed with
        # _init_setup_model=False, so self.policy does not exist yet at this
        # point; _setup_model is the hook both the fresh and the load path
        # pass through.
        if getattr(self, "policy", None) is not None:
            self._build_cost_critic()

    def _setup_model(self) -> None:
        # BaseAlgorithm.load restores replay_buffer_class from the source
        # checkpoint's saved data, which would silently hand us a plain
        # DictReplayBuffer with no cost storage. Force it back.
        self.replay_buffer_class = CostReplayBuffer
        super()._setup_model()
        self._lambda = float(getattr(self, "init_lambda", self._lambda))
        if not hasattr(self, "cost_critic"):
            self._build_cost_critic()

    # ------------------------------------------------------------ cost critic
    def _build_cost_critic(self):
        """A standard twin-Q scalar critic. The reward critic is distributional
        (that is what TQC is for); the cost critic does not need to be, and a
        plain critic is far easier to pre-train and to read off."""
        kwargs = self.policy._update_features_extractor(self.policy.critic_kwargs.copy())
        kwargs.pop("n_quantiles", None)
        kwargs.pop("n_critics", None)
        self.cost_critic = ContinuousCritic(
            self.observation_space, self.action_space,
            net_arch=kwargs.get("net_arch", [256, 256]),
            features_extractor=kwargs["features_extractor"],
            features_dim=kwargs["features_dim"],
            n_critics=2, normalize_images=False,
        ).to(self.device)
        self.cost_critic_target = ContinuousCritic(
            self.observation_space, self.action_space,
            net_arch=kwargs.get("net_arch", [256, 256]),
            features_extractor=kwargs["features_extractor"],
            features_dim=kwargs["features_dim"],
            n_critics=2, normalize_images=False,
        ).to(self.device)
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
        self.cost_critic.optimizer = th.optim.Adam(
            self.cost_critic.parameters(), lr=self.lr_schedule(1))

    @property
    def lagrange_multiplier(self) -> float:
        return self._lambda

    def record_episode_cost(self, episode_cost: float, n_steps: int):
        """Feed one finished episode to the multiplier update."""
        if n_steps > 0:
            self._episode_costs.append(float(episode_cost) / float(n_steps))

    def _update_lambda(self):
        """Projected gradient ascent on the multiplier.

        Uses mean per-step episode cost, so the comparison against
        ``cost_budget`` is scale-free with respect to episode length.
        """
        if not self._episode_costs:
            return
        measured = float(np.mean(self._episode_costs))
        self._lambda = float(np.clip(
            self._lambda + self.lambda_lr * (measured - self.cost_budget),
            0.0, self.lambda_max))
        return measured

    # ------------------------------------------------------------------ train
    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.cost_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coefs, actor_losses, critic_losses, cost_losses, qc_means = [], [], [], [], []

        for gradient_step in range(gradient_steps):
            replay_data, costs = self.replay_buffer.sample_with_cost(
                batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            # ---- cost critic: plain TD on cost, no entropy bonus ------------
            # Cost is a constraint, not a return to be explored toward, so the
            # entropy term that appears in the reward target is absent here.
            with th.no_grad():
                next_actions, _ = self.actor.action_log_prob(replay_data.next_observations)
                next_qc = th.cat(self.cost_critic_target(
                    replay_data.next_observations, next_actions), dim=1)
                next_qc, _ = th.max(next_qc, dim=1, keepdim=True)   # pessimistic on cost
                target_qc = costs + (1 - replay_data.dones) * self.cost_gamma * next_qc

            current_qc = self.cost_critic(replay_data.observations, replay_data.actions)
            cost_loss = sum(F.mse_loss(q, target_qc) for q in current_qc)
            cost_losses.append(cost_loss.item())
            self.cost_critic.optimizer.zero_grad()
            cost_loss.backward()
            self.cost_critic.optimizer.step()

            if not self.cost_critic_only:
                # ---- reward critic: unchanged TQC ---------------------------
                with th.no_grad():
                    next_actions, next_log_prob = self.actor.action_log_prob(
                        replay_data.next_observations)
                    next_quantiles = self.critic_target(
                        replay_data.next_observations, next_actions)
                    n_target = (self.critic.quantiles_total
                                - self.top_quantiles_to_drop_per_net * self.critic.n_critics)
                    next_quantiles, _ = th.sort(next_quantiles.reshape(batch_size, -1))
                    next_quantiles = next_quantiles[:, :n_target]
                    target_q = next_quantiles - ent_coef * next_log_prob.reshape(-1, 1)
                    target_q = replay_data.rewards + (1 - replay_data.dones) * discounts * target_q
                    target_q.unsqueeze_(dim=1)

                current_quantiles = self.critic(replay_data.observations, replay_data.actions)
                critic_loss = quantile_huber_loss(current_quantiles, target_q,
                                                  sum_over_quantiles=False)
                critic_losses.append(critic_loss.item())
                self.critic.optimizer.zero_grad()
                critic_loss.backward()
                self.critic.optimizer.step()

                # ---- actor: reward minus lambda-weighted cost ---------------
                qf_pi = self.critic(replay_data.observations, actions_pi
                                    ).mean(dim=2).mean(dim=1, keepdim=True)
                qc_pi = th.cat(self.cost_critic(replay_data.observations, actions_pi),
                               dim=1).max(dim=1, keepdim=True).values
                qc_means.append(qc_pi.mean().item())

                # Dividing by (1 + lambda) keeps the actor gradient magnitude
                # roughly constant as lambda grows, which is the standard fix
                # for Lagrangian methods destabilising the policy step.
                actor_loss = ((ent_coef * log_prob - qf_pi + self._lambda * qc_pi)
                              / (1.0 + self._lambda)).mean()
                actor_losses.append(actor_loss.item())
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.cost_critic.parameters(),
                              self.cost_critic_target.parameters(), self.tau)
                if not self.cost_critic_only:
                    polyak_update(self.critic.parameters(),
                                  self.critic_target.parameters(), self.tau)
                    polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        measured = self._update_lambda() if not self.cost_critic_only else None

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("safety/cost_critic_loss", np.mean(cost_losses))
        self.logger.record("safety/lambda", self._lambda)
        if measured is not None:
            self.logger.record("safety/measured_cost_per_step", measured)
            self.logger.record("safety/cost_budget", self.cost_budget)
        if actor_losses:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
            self.logger.record("train/critic_loss", np.mean(critic_losses))
            self.logger.record("safety/qc_pi_mean", np.mean(qc_means))

    # ------------------------------------------------------------ persistence
    def _excluded_save_params(self):
        return super()._excluded_save_params()

    def save_cost_critic(self, path):
        th.save({"cost_critic": self.cost_critic.state_dict(),
                 "cost_critic_target": self.cost_critic_target.state_dict(),
                 "lambda": self._lambda}, path)

    def load_cost_critic(self, path, restore_lambda: bool = False):
        """Load a pre-trained cost critic.

        ``restore_lambda`` defaults to False on purpose. A critic saved during
        offline pre-training carries ``lambda == 0`` (the multiplier is pinned
        while the actor is frozen), so restoring it silently overwrote an
        explicit init_lambda and left the constraint inert -- see
        runs/c5b_20260925_lambda_clobbered/, where a configured lambda of 2.0
        became 0.159.
        """
        blob = th.load(path, map_location=self.device, weights_only=False)
        self.cost_critic.load_state_dict(blob["cost_critic"])
        self.cost_critic_target.load_state_dict(blob["cost_critic_target"])
        if restore_lambda:
            self._lambda = float(blob.get("lambda", self._lambda))
