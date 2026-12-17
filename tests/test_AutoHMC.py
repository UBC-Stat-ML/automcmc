from tests import utils as testutils

import unittest

import jax
from jax import numpy as jnp

from automcmc import autohmc

def cathetus(c, a):
    return jnp.sqrt((c - a) * (c + a))

def std_normal_pot(x):
    return 0.5*jnp.square(x).sum()

class TestAutoHMC(unittest.TestCase):

    def test_leapfrog_against_exact(self):
        # In 1D, the leapfrog updates for the system
        #   H(q,p) = q^2/2 + p^2/2
        # has exact solution for h<2 (stability regime).
        h = 1.0 # <2
        q0 = 2.0
        p0 = -1.0
        n_steps = 12

        # get exact solution
        # adapted from a Gemini answer
        ns = jnp.arange(n_steps+1)
        omega_tilde = (2.0 / h) * jnp.arcsin(0.5 * h)
        period = 2 * jnp.pi / omega_tilde
        atol = 32*jnp.finfo(period.dtype).eps
        self.assertAlmostEqual(jnp.modf(period)[0], 0, delta=atol) # integer
        period_int = int(jnp.rint(period))
        self.assertEqual(period_int, 6)
        omega_eff = cathetus(1, 0.5*h)
        A = jnp.hypot(q0, p0 / omega_eff)
        phi = jnp.arctan2(-p0, q0 * omega_eff)
        q_exact = A * jnp.cos(omega_tilde * ns * h + phi)
        p_exact = -A * omega_eff * jnp.sin(omega_tilde * ns * h + phi)

        # check periodicity
        self.assertAlmostEqual(q_exact[period_int], q0, delta=atol)
        self.assertAlmostEqual(p_exact[period_int], p0, delta=atol)
        self.assertAlmostEqual(q_exact[-1], q0, delta=atol)
        self.assertAlmostEqual(p_exact[-1], p0, delta=atol)

        # check autohmc
        init_params = jnp.array([q0])
        kernel = autohmc.AutoHMC(potential_fn = std_normal_pot)
        state = kernel.init(jax.random.key(2), 0, init_params, (), {})
        state = kernel.update_log_densities(state.replace(p_flat = jnp.array([p0])))
        for i in range(1,n_steps+1):
            qn = q_exact[i]
            pn = p_exact[i]
            kernel.n_leapfrog_steps = i
            new_state = kernel.involution(h, state)
            self.assertAlmostEqual(new_state.x[0], qn, delta=atol)
            self.assertAlmostEqual(-new_state.p_flat[0], pn, delta=atol) # undo flip


    # test gradient function
    def test_gradient(self):
        def true_grad(x):
            return 2*(x-2)
        rng_key = jax.random.key(1234)
        init_val = jnp.array([1., 2.])
        for forward_mode_ad in (False, True):
            rng_key, init_key = jax.random.split(rng_key)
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
                rng_key, x_key = jax.random.split(state.rng_key)
                x = jax.random.normal(x_key, init_val.shape) # note: not the target
                state = state.replace(x = x)
                state = kernel.update_log_densities(kernel.refresh_aux_vars(state))
                self.assertEqual(
                    state.tempered_potential,
                    testutils.gaussian_potential(x)
                )
                self.assertTrue(jnp.all(state.grad_flat == true_grad(x)))


if __name__ == '__main__':
    unittest.main()
