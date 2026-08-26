"""Numerical equivalence tests for the MiniZero Othello translation."""

import equinox as eqx
import jax
import numpy as np
import pytest

jax.config.update("jax_platforms", "cpu")

from avi.environments.go import Go9x9
from avi.environments.othello import Othello
from avi.minizero.checkpoint import create_network, load_checkpoint
from avi.minizero.torchax.go import MiniZeroAZNet as GoMiniZeroAZNet
from avi.minizero.torchax.othello import MiniZeroAZNet
from avi.minizero.torchax.translate import load_pt_to_equinox
from avi.paths import MODEL_ROOT

MINIZERO_ROOT = MODEL_ROOT / "minizero"
TORCH_CHECKPOINT = MINIZERO_ROOT / "othello_az_n200.pt"
EQUINOX_CHECKPOINT = MINIZERO_ROOT / "othello_az_n200.eqx"
GO_TORCH_CHECKPOINT = MINIZERO_ROOT / "go_9x9_az_n200.pt"
GO_EQUINOX_CHECKPOINT = MINIZERO_ROOT / "go_9x9_az_n200.eqx"


@pytest.mark.skipif(not TORCH_CHECKPOINT.exists(), reason="MiniZero Torch checkpoint is not available")
def test_othello_equinox_matches_torchax():
    env = Othello(gamma=1.0)
    state = env.init()

    torchax_net = MiniZeroAZNet(str(TORCH_CHECKPOINT))
    equinox_net, equinox_state = create_network("othello", precision="float32")
    equinox_net, equinox_state = load_pt_to_equinox(str(TORCH_CHECKPOINT), equinox_net, equinox_state)
    equinox_net = eqx.nn.inference_mode(equinox_net)

    (torchax_policy, torchax_value), _ = torchax_net(state, {})
    (equinox_policy, equinox_value), _ = equinox_net(state, equinox_state)

    equinox_policy = np.asarray(equinox_policy)
    torchax_policy = np.asarray(torchax_policy)
    np.testing.assert_allclose(equinox_policy, torchax_policy, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.argmax(equinox_policy), np.argmax(torchax_policy))
    np.testing.assert_allclose(np.asarray(equinox_value), np.asarray(torchax_value), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not TORCH_CHECKPOINT.exists() or not EQUINOX_CHECKPOINT.exists(),
    reason="MiniZero checkpoints are not available",
)
def test_saved_othello_checkpoint_matches_torchax():
    env = Othello(gamma=1.0)
    torchax_net = MiniZeroAZNet(str(TORCH_CHECKPOINT))
    equinox_net, equinox_state = load_checkpoint(str(EQUINOX_CHECKPOINT), "othello", precision="float32")

    state = env.init()
    for _ in range(4):
        (torchax_policy, torchax_value), _ = torchax_net(state, {})
        (equinox_policy, equinox_value), _ = equinox_net(state, equinox_state)

        np.testing.assert_allclose(np.asarray(equinox_policy), np.asarray(torchax_policy), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(equinox_value), np.asarray(torchax_value), atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(np.argmax(equinox_policy), np.argmax(torchax_policy))

        action = int(np.flatnonzero(np.asarray(state.legal_action_mask))[0])
        state = env.step(state, action)


@pytest.mark.skipif(not GO_TORCH_CHECKPOINT.exists(), reason="Go MiniZero Torch checkpoint is not available")
def test_go_equinox_matches_torchax():
    env = Go9x9(gamma=1.0)
    state = env.init()

    torchax_net = GoMiniZeroAZNet(str(GO_TORCH_CHECKPOINT))
    equinox_net, equinox_state = create_network("go9x9", precision="float32")
    equinox_net, equinox_state = load_pt_to_equinox(str(GO_TORCH_CHECKPOINT), equinox_net, equinox_state)
    equinox_net = eqx.nn.inference_mode(equinox_net)

    (torchax_policy, torchax_value), _ = torchax_net(state, {})
    (equinox_policy, equinox_value), _ = equinox_net(state, equinox_state)

    np.testing.assert_allclose(np.asarray(equinox_policy), np.asarray(torchax_policy), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(equinox_value), np.asarray(torchax_value), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.argmax(equinox_policy), np.argmax(torchax_policy))


@pytest.mark.skipif(
    not GO_TORCH_CHECKPOINT.exists() or not GO_EQUINOX_CHECKPOINT.exists(),
    reason="Go MiniZero checkpoints are not available",
)
def test_saved_go_checkpoint_matches_torchax():
    env = Go9x9(gamma=1.0)
    torchax_net = GoMiniZeroAZNet(str(GO_TORCH_CHECKPOINT))
    equinox_net, equinox_state = load_checkpoint(str(GO_EQUINOX_CHECKPOINT), "go9x9", precision="float32")

    state = env.init()
    for _ in range(4):
        (torchax_policy, torchax_value), _ = torchax_net(state, {})
        (equinox_policy, equinox_value), _ = equinox_net(state, equinox_state)

        np.testing.assert_allclose(np.asarray(equinox_policy), np.asarray(torchax_policy), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(equinox_value), np.asarray(torchax_value), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.argmax(equinox_policy), np.argmax(torchax_policy))

        action = int(np.flatnonzero(np.asarray(state.legal_action_mask))[0])
        state = env.step(state, action)
