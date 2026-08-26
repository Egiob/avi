import logging
import os
import time

import equinox as eqx
import jax

from avi.evaluation.datasets import SolvedDatasetEvaluator, load_hex_prediction_dataset
from avi.evaluation.matches import custom_eval
from avi.evaluation.openings import OracleOpeningEvaluator, load_hex_openings
from avi.evaluation.oracle import HexOracle

logger = logging.getLogger(__name__)


class HexEvaluator:
    def __init__(self, env, policy, vmap_policy, save_dir, play_vs_oracle):
        logger.debug("Initializing HexEvaluator")
        self.vmap_policy_fn = eqx.filter_jit(vmap_policy)
        self.vmap_step_fn = jax.jit(jax.vmap(env.step))
        self.env = env
        self.oracle = HexOracle()
        self.opening_evaluator = None
        if self.oracle.available:
            self.opening_evaluator = OracleOpeningEvaluator(
                env, self.vmap_step_fn, self.vmap_policy_fn, self.oracle, load_hex_openings
            )
        self.dataset_evaluator = SolvedDatasetEvaluator({"hex": load_hex_prediction_dataset(env)}, self.vmap_policy_fn)

        self.total_grad_steps = 0
        self.save_dir = save_dir

        self.play_vs_oracle = play_vs_oracle

    def run_prediction_eval(self, random_key, net, net_state):
        return self.dataset_evaluator.evaluate(random_key, net, net_state)

    def run_opening_eval(self, random_key, net, net_state):
        df = self.opening_evaluator.evaluate(random_key, net, net_state)

        df["error"] = df.reward < df.opening_value
        df["error_possible"] = df.opening_value >= 0

        df_error = df[df.error_possible]
        error_rate = df_error.error.mean()
        return df, error_rate

    def run_eval_hth(self, net1, net_state1, net2, net_state2, random_key, vmap_policy1, vmap_policy2):
        rewards = custom_eval(
            self.env,
            net1,
            net_state1,
            net2,
            net_state2,
            self.opening_evaluator.states,
            random_key,
            vmap_policy_fn=vmap_policy1,
            vmap_opp_policy_fn=vmap_policy2,
        )

        return rewards

    def train_eval(self, net, net_state, random_key):
        metrics = {}

        if self.opening_evaluator is not None and self.play_vs_oracle:
            t0_oracle = time.time()
            random_key, subkey = jax.random.split(random_key)
            eval_df, error_rate = self.run_opening_eval(subkey, net, net_state)
            os.makedirs(os.path.join(self.save_dir, "oracle_eval"), exist_ok=True)
            save_path = os.path.join(self.save_dir, "oracle_eval", f"openings_{self.total_grad_steps}.parquet")
            eval_df.to_parquet(save_path, compression="zstd")
            metrics["error_rate"] = error_rate
            logger.debug(f"Oracle eval time: {time.time() - t0_oracle:.2f}s")

        random_key, subkey = jax.random.split(random_key)
        prediction = self.run_prediction_eval(subkey, net, net_state)["hex"]

        metrics["oracle_mae"] = prediction["mae"]
        metrics["oracle_regret"] = prediction["regret"]

        return metrics
