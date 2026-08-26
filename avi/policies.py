import jax
import jax.numpy as jnp

from avi.algorithms.avi import compute_greedy_negamax
from avi.algorithms.az_core import az_policy
from avi.mcts import mcts_action


def abstract_policy_function(net, net_state, state, random_key):
    raise NotImplementedError("This is an abstract policy function.")


def get_greedy_policy(env):
    def greedy_policy(net, net_state, state, random_key):
        return compute_greedy_negamax(state, net, net_state, env)[0]

    vmap_greedy_policy = jax.vmap(greedy_policy, in_axes=(None, None, 0, 0))
    return greedy_policy, vmap_greedy_policy


def get_alphazero_puct_policy(
    env,
    n_sim,
    temperature,
    dirichlet_fraction,
    dirichlet_alpha,
    c_init,
    use_kernels=True,
):
    def alphazero_policy(net, net_state, state, random_key):
        a = vmap_alphazero_policy(
            net=net,
            net_state=net_state,
            state=jax.tree.map(lambda x: x[None], state),
            random_key=random_key[None],
        )

        return a[0]

    def vmap_alphazero_policy(net, net_state, state, random_key):
        random_key = random_key[0]
        _use_kernels = use_kernels
        if jax.default_backend() == "cpu":
            _use_kernels = False
        action, _, _ = az_policy(
            net,
            net_state,
            state,
            random_key,
            n_simulations=n_sim,
            env=env,
            use_simulate_kernel=_use_kernels,
            use_backward_kernel=_use_kernels,
            pb_c_init=c_init,
            dirichlet_fraction=dirichlet_fraction,
            dirichlet_alpha=dirichlet_alpha,
            temperature=jnp.asarray(temperature),
        )

        return action

    return alphazero_policy, vmap_alphazero_policy


def get_alphazero_puct_cross_inference_policy(
    env,
    n_sim,
    temperature,
    dirichlet_fraction,
    dirichlet_alpha,
    c_init,
    use_kernels=True,
):
    def alphazero_policy(net, net_state, state, random_key):
        actions = vmap_alphazero_policy(
            net=net,
            net_state=net_state,
            state=jax.tree.map(lambda x: x[None], state),
            random_key=random_key[None],
        )
        return actions[0]

    def vmap_alphazero_policy(net, net_state, state, random_key):
        random_key = random_key[0]
        use_kernel = use_kernels and jax.default_backend() != "cpu"
        policy_net, value_net = net
        policy_state, value_state = net_state

        action, _, _ = az_policy(
            policy_net,
            policy_state,
            state,
            random_key,
            n_simulations=n_sim,
            env=env,
            use_simulate_kernel=use_kernel,
            use_backward_kernel=use_kernel,
            pb_c_init=c_init,
            dirichlet_fraction=dirichlet_fraction,
            dirichlet_alpha=dirichlet_alpha,
            temperature=jnp.asarray(temperature),
            value_net=value_net,
            value_net_state=value_state,
        )
        return action

    return alphazero_policy, vmap_alphazero_policy


def create_policy(env, inference):
    """Create the scalar and batched policies described by an inference config."""
    inference_type = inference["type"]
    if inference_type == "greedy":
        return get_greedy_policy(env)
    if inference_type == "policynet":
        return get_policynet_policy()
    if inference_type == "puct":
        return get_alphazero_puct_policy(
            env,
            n_sim=inference["n_simulations"],
            temperature=inference["temperature"],
            dirichlet_fraction=inference["dirichlet_fraction"],
            dirichlet_alpha=inference["dirichlet_alpha"],
            c_init=inference["c_init"],
        )
    if inference_type == "cross":
        raise ValueError("cross inference requires an opponent and is only valid for head-to-head evaluation")
    raise ValueError(f"Unknown inference type: {inference_type}")


def get_policynet_policy():
    def policynet_policy(net, net_state, state, random_key):
        (logits, v), _ = net(state, net_state)
        masked_logits = jnp.where(state.legal_action_mask, logits, -1e9)
        action = jax.random.categorical(random_key, masked_logits)
        return action

    vmap_policynet_policy = jax.vmap(policynet_policy, in_axes=(None, None, 0, 0))
    return policynet_policy, vmap_policynet_policy


def get_random_policy(env):
    def random_policy(net, net_state, state, random_key):
        lam = state.legal_action_mask
        idx = jax.random.choice(random_key, jnp.arange(env.n_actions), (), p=lam / lam.sum())
        return idx

    vmap_random_policy = jax.vmap(random_policy, in_axes=(None, None, 0, 0))
    return random_policy, vmap_random_policy


def get_mcts_policy(env, n_simulations):
    def mcts_policy(net, net_state, state, random_key):
        return mcts_action(random_key, state, n_simulations=n_simulations, env=env)

    vmap_mcts_policy = jax.vmap(mcts_policy, in_axes=(None, None, 0, 0))
    return mcts_policy, vmap_mcts_policy
