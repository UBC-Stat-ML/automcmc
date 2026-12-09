from tests import utils as testutils

import unittest

import jax
from jax import numpy as jnp

from automcmc import autohmc

class TestAutoHMC(unittest.TestCase):

    # test gradient function
    def test_gradient(self):
        def true_grad(x):
            return 2*(x-2)
        rng_key = jax.random.key(1234)
        init_val = jnp.array([1., 2.])
        rng_key, init_key = jax.random.split(rng_key)
        for forward_mode_ad in (False, True):
            kernel = autohmc.AutoMALA(
                potential_fn=testutils.gaussian_potential,
                forward_mode_ad=forward_mode_ad
            )
            state = kernel.init(init_key, 0, init_val, None, None)

            # test initial value
            self.assertEqual(
                state.tempered_potential,
                testutils.gaussian_potential(init_val)
            )
            self.assertTrue(jnp.all(state.grad_flat == true_grad(init_val)))

            # test additional random values
            for _ in range(20):
                rng_key, x_key = jax.random.split(rng_key)
                x = jax.random.normal(x_key, init_val.shape)
                state = state.replace(x=x)
                state = kernel.update_log_joint(
                    state, state.base_precond_state
                )
                self.assertEqual(
                    state.tempered_potential,
                    testutils.gaussian_potential(x)
                )
                self.assertTrue(jnp.all(state.grad_flat == true_grad(x)))

if __name__ == '__main__':
    unittest.main()
