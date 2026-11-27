"""Constrained-RL components: cost signal, cost critic, Lagrangian TQC.

Separate from competition_agent/shield/, which is research-only and cannot ship
(it overrides actions by search). Everything here shapes the TRAINING signal
only -- the deployed policy is still a plain RL actor, which is what the
competition rules require.
"""
