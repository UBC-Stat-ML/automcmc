from tests import utils as testutils

import time
import unittest
from itertools import product

import jax
from jax import numpy as jnp

import numpyro
from numpyro.infer import MCMC

from automcmc import autohmc, utils, preconditioning, selectors

def cathetus(c, a):
    return jnp.sqrt((c - a) * (c + a))

def std_normal_pot(x):
    return 0.5*jnp.square(x).sum()

class TestAutoHMC(unittest.TestCase):
    TESTED_PRECONDITIONERS = (
        preconditioning.FixedDiagonalPreconditioner(),
        preconditioning.FixedDensePreconditioner()
    )

    TESTED_SELECTORS = (
        selectors.SymmetricSelector(),
        selectors.DualAveragingSelector()
    )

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


    # test eight schools against values shown here
    # https://num.pyro.ai/en/stable/getting_started.html
    def test_numpyro_eight_schools(self):
        long_run_means = jnp.array(
            [4.08, 3.96, 6.48, 4.95, 3.65, 4.56, 3.41, 3.58, 6.31, 4.81]
        )
        long_run_sds = jnp.array(
            [3.51, 3.31, 5.72, 5.1, 5.58, 5.04, 4.79, 4.8, 5.17, 5.38]
        )
        rng_key = jax.random.key(4)
        rtol = 0.3
        n_rounds = 14
        n_warmup, n_keep = utils.split_n_rounds(n_rounds)
        model, model_args, model_kwargs = testutils.make_eight_schools()
        for prec, sel in product(
            self.TESTED_PRECONDITIONERS,
            self.TESTED_SELECTORS
            ):
            with self.subTest(
                prec=prec,
                sel=sel
                ):
                print(
                    f"prec_type={type(prec)}, "
                    f"sel_type={type(sel)}"
                )
                rng_key, run_key = jax.random.split(rng_key)
                kernel = autohmc.AutoHMC(
                    model,
                    n_leapfrog_steps=3,
                    selector=sel,
                    preconditioner = prec
                )
                mcmc = MCMC(
                    kernel,
                    num_warmup=n_warmup,
                    num_samples=n_keep,
                    progress_bar=False
                )
                t_start = time.perf_counter()
                mcmc.run(run_key, *model_args, **model_kwargs)
                mcmc_time = time.perf_counter() - t_start
                state = mcmc.last_state
                summary = numpyro.diagnostics.summary(mcmc.get_samples(True))
                max_grd = max(v["r_hat"].max() for v in summary.values())
                min_ess = min(v["n_eff"].min() for v in summary.values())
                print(f'Elapsed (s) = {mcmc_time}')
                print(f'max(rhat) = {max_grd}')
                print(f'min(ess) = {min_ess}')
                print(f'min(ess) / sec = {min_ess/mcmc_time}')
                print(f'base_step_size = {state.base_step_size}')
                print(f'mean_acc_prob = {state.round_stats.mean_acc_prob}')
                print(f'rev_rate = {state.round_stats.rev_rate}')
                self.assertLess(max_grd, 1.1)
                self.assertGreater(min_ess, 16)
                sample_means = jax.flatten_util.ravel_pytree(
                    [v["mean"] for v in summary.values()]
                )[0]
                sample_stds = jax.flatten_util.ravel_pytree(
                    [v["std"] for v in summary.values()]
                )[0]
                self.assertTrue(
                    jnp.allclose(sample_means, long_run_means, rtol=rtol),
                    f"sample_mean={sample_means}\nlong_run_means={long_run_means}"
                )
                self.assertTrue(
                    jnp.allclose(sample_stds, long_run_sds, rtol=rtol),
                    f"sample_stds={sample_stds}\nlong_run_sds={long_run_sds}"
                )

if __name__ == '__main__':
    unittest.main()
