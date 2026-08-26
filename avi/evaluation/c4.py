import logging
import os
import time

import equinox as eqx
import jax

from avi.evaluation.datasets import SolvedDatasetEvaluator, load_c4_prediction_datasets
from avi.evaluation.matches import custom_eval
from avi.evaluation.openings import OracleOpeningEvaluator, load_c4_openings
from avi.evaluation.oracle import C4Oracle

logger = logging.getLogger(__name__)


class C4Evaluator:
    def __init__(self, env, policy, vmap_policy, save_dir, play_vs_oracle):
        logger.debug("Creating C4Evaluator")
        self.oracle = C4Oracle()
        self.vmap_policy_fn = eqx.filter_jit(vmap_policy)
        self.vmap_step_fn = jax.jit(jax.vmap(env.step))
        self.env = env

        self.opening_evaluator = None
        if self.oracle.available:
            self.opening_evaluator = OracleOpeningEvaluator(
                env,
                self.vmap_step_fn,
                self.vmap_policy_fn,
                self.oracle,
                load_c4_openings,
                metadata_update=lambda seqs, actions: [s + str(int(a) + 1) for s, a in zip(seqs, actions)],
            )
        self.dataset_evaluator = SolvedDatasetEvaluator(load_c4_prediction_datasets(env), self.vmap_policy_fn)

        self.total_grad_steps = 0
        self.save_dir = save_dir

        self.play_vs_oracle = play_vs_oracle

    def run_opening_eval(self, random_key, net, net_state):
        df = self.opening_evaluator.evaluate(random_key, net, net_state)

        df["blunder"] = df.reward == -df.opening_value
        df["error"] = df.reward < df.opening_value
        df["blunder_possible"] = df.opening_value == 1
        df["error_possible"] = df.opening_value >= 0

        df_blunder = df[df.blunder_possible]
        blunder_rate = df_blunder.blunder.mean()

        df_error = df[df.error_possible]
        error_rate = df_error.error.mean()
        return df, error_rate, blunder_rate

    def run_prediction_eval(self, random_key, net, net_state):
        return self.dataset_evaluator.evaluate(random_key, net, net_state)

    def run_eval_hth(self, net1, net_state1, net2, net_state2, random_key, vmap_policy1, vmap_policy2):
        # head to head eval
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
        t0_oracle = time.time()
        metrics = {}
        os.makedirs(os.path.join(self.save_dir, "oracle_eval"), exist_ok=True)

        if self.opening_evaluator is not None and self.play_vs_oracle:
            random_key, subkey = jax.random.split(random_key)
            eval_df, error_rate, blunder_rate = self.run_opening_eval(subkey, net, net_state)

            save_path = os.path.join(self.save_dir, "oracle_eval", f"openings_{self.total_grad_steps}.parquet")
            eval_df.to_parquet(save_path, compression="zstd")

            metrics["error_rate"] = float(error_rate)
            metrics["blunder_rate"] = float(blunder_rate)
            logging.debug(f"Oracle play eval: {time.time() - t0_oracle:.2f}s")

        t0_oracle = time.time()
        random_key, subkey = jax.random.split(random_key)
        pred_res = self.run_prediction_eval(subkey, net, net_state)

        for ename in ["random", "greedy"]:
            df = pred_res[ename]["df"]
            df.to_parquet(
                os.path.join(self.save_dir, "oracle_eval", f"{ename}_{self.total_grad_steps}.parquet"),
                compression="zstd",
            )
            metrics["oracle_" + ename + "_mae"] = float(pred_res[ename]["mae"])
            metrics["oracle_" + ename + "_regret"] = float(pred_res[ename]["regret"])

        logging.debug(f"Oracle metrics eval: {time.time() - t0_oracle:.2f}s")
        return metrics
