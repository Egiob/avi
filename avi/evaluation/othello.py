import logging
import time

import equinox as eqx
import jax

from avi.evaluation.matches import custom_eval
from avi.evaluation.minizero import MiniZeroAgent
from avi.evaluation.openings import generate_othello_openings

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class OthelloEvaluator:
    def __init__(
        self,
        env,
        policy,
        vmap_policy,
        save_dir,
        minizero_c_init,
        minizero_temperature,
        minizero_dirichlet_fraction,
        minizero_dirichlet_alpha,
        minizero_n_sim,
        minizero_checkpoint=None,
    ):
        self.vmap_policy_fn = eqx.filter_jit(vmap_policy)
        self.vmap_step_fn = jax.jit(jax.vmap(env.step))

        self.env = env

        if not minizero_checkpoint:
            raise ValueError("Othello evaluation requires eval.minizero.checkpoint")
        self.minizero_agent = MiniZeroAgent(
            env=env,
            game_name="othello",
            checkpoint=minizero_checkpoint,
            c_init=minizero_c_init,
            temperature=minizero_temperature,
            dirichlet_fraction=minizero_dirichlet_fraction,
            dirichlet_alpha=minizero_dirichlet_alpha,
            n_simulations=minizero_n_sim,
        )

        self.init_states = generate_othello_openings(env)

    def run_eval_policynet(self, net, net_state, random_key):
        rewards = custom_eval(
            self.env,
            net,
            net_state,
            self.minizero_agent.net,
            self.minizero_agent.net_state,
            self.init_states,
            random_key,
            self.vmap_policy_fn,
            self.minizero_agent.vmap_policynet_policy,
        )

        return rewards

    def run_eval_uct(self, net, net_state, random_key):
        rewards = custom_eval(
            self.env,
            net,
            net_state,
            self.minizero_agent.net,
            self.minizero_agent.net_state,
            self.init_states,
            random_key,
            self.vmap_policy_fn,
            self.minizero_agent.vmap_uct_policy,
        )

        return rewards

    def run_eval_cross(self, net, net_state, random_key):
        rewards = custom_eval(
            self.env,
            (self.minizero_agent.net, net),
            (self.minizero_agent.net_state, net_state),
            self.minizero_agent.net,
            self.minizero_agent.net_state,
            self.init_states,
            random_key,
            self.minizero_agent.vmap_cross_policy,
            self.minizero_agent.vmap_uct_policy,
        )

        return rewards

    def train_eval(self, net, net_state, random_key):
        metrics = {}

        t0 = time.time()
        random_key, subkey = jax.random.split(random_key)
        pn_score0, pn_score1 = self.run_eval_policynet(net, net_state, subkey)
        random_key, subkey = jax.random.split(random_key)
        az_score0, az_score1 = self.run_eval_uct(net, net_state, subkey)
        random_key, subkey = jax.random.split(random_key)
        cross_score_0, cross_score_1 = self.run_eval_cross(net, net_state, subkey)

        metrics["minizero_policynet_score0"] = float(pn_score0)
        metrics["minizero_policynet_score1"] = float(pn_score1)
        metrics["minizero_policynet_score"] = (float(pn_score0) + float(pn_score1)) / 2
        metrics["minizero_uct_score0"] = float(az_score0)
        metrics["minizero_uct_score1"] = float(az_score1)
        metrics["minizero_uct_score"] = (float(az_score0) + float(az_score1)) / 2
        metrics["minizero_cross_score0"] = float(cross_score_0)
        metrics["minizero_cross_score1"] = float(cross_score_1)
        metrics["minizero_cross_score"] = (float(cross_score_0) + float(cross_score_1)) / 2

        logger.debug(f"MiniZero evaluation time: {time.time() - t0:.2f}s")
        return metrics
