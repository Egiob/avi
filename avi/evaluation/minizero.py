"""Shared MiniZero agent construction for Go and Othello evaluation."""

import equinox as eqx

from avi.minizero.checkpoint import load_checkpoint
from avi.policies import (
    get_alphazero_puct_cross_inference_policy,
    get_alphazero_puct_policy,
    get_policynet_policy,
)


class MiniZeroAgent:
    def __init__(
        self,
        *,
        env,
        game_name,
        checkpoint,
        c_init,
        temperature,
        dirichlet_fraction,
        dirichlet_alpha,
        n_simulations,
    ):
        self.net, self.net_state = load_checkpoint(checkpoint, game_name)
        _, self.vmap_policynet_policy = get_policynet_policy()
        _, self.vmap_uct_policy = get_alphazero_puct_policy(
            env, n_simulations, temperature, dirichlet_fraction, dirichlet_alpha, c_init, use_kernels=True
        )
        _, self.vmap_cross_policy = get_alphazero_puct_cross_inference_policy(
            env, n_simulations, temperature, dirichlet_fraction, dirichlet_alpha, c_init, use_kernels=True
        )
        self.vmap_policynet_policy = eqx.filter_jit(self.vmap_policynet_policy)
        self.vmap_uct_policy = eqx.filter_jit(self.vmap_uct_policy)
        self.vmap_cross_policy = eqx.filter_jit(self.vmap_cross_policy)


__all__ = ["MiniZeroAgent"]
