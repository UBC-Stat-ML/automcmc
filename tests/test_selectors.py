from tests import utils as testutils

import unittest

import jax
from jax import numpy as jnp

from numpyro.infer import MCMC

from automcmc import autorwmh
from automcmc import selectors
from automcmc import utils

class TestSelectors(unittest.TestCase):

    def test_autostep_selectors(self):
        params = jnp.array([-1.5, -0.5])
        exp_params = jnp.exp(params)
        asym_sel = selectors.AsymmetricSelector()
        sym_sel = selectors.SymmetricSelector()
        det_asym_sel = selectors.DeterministicAsymmetricSelector(
            p_lo=exp_params[0], p_hi=exp_params[1]
        )
        det_sym_sel = selectors.DeterministicSymmetricSelector(
            p_lo=exp_params[0], p_hi=exp_params[1]
        )

        # check deterministic selectors return the given params
        self.assertTrue(
            jnp.allclose(det_asym_sel.draw_parameters(None), params)
        )
        self.assertTrue(
            jnp.allclose(det_sym_sel.draw_parameters(None), params)
        )

        # sym and asym should give different decisions here
        log_diff = jnp.float32(0.8)
        self.assertTrue(asym_sel.should_grow(params, log_diff))
        self.assertTrue(det_asym_sel.should_grow(params, log_diff))
        self.assertFalse(sym_sel.should_grow(params, log_diff))
        self.assertFalse(det_sym_sel.should_grow(params, log_diff))
        self.assertFalse(asym_sel.should_shrink(params, log_diff))
        self.assertFalse(det_asym_sel.should_shrink(params, log_diff))
        self.assertFalse(sym_sel.should_shrink(params, log_diff))
        self.assertFalse(det_sym_sel.should_shrink(params, log_diff))

        # sym and asym should agree in the following 2 cases
        log_diff = jnp.float32(-2)
        self.assertFalse(asym_sel.should_grow(params, log_diff))
        self.assertFalse(det_asym_sel.should_grow(params, log_diff))
        self.assertFalse(sym_sel.should_grow(params, log_diff))
        self.assertFalse(det_sym_sel.should_grow(params, log_diff))
        self.assertTrue(asym_sel.should_shrink(params, log_diff))
        self.assertTrue(det_asym_sel.should_shrink(params, log_diff))
        self.assertTrue(sym_sel.should_shrink(params, log_diff))
        self.assertTrue(det_sym_sel.should_shrink(params, log_diff))

        log_diff = jnp.float32(0)
        self.assertTrue(asym_sel.should_grow(params, log_diff))
        self.assertTrue(det_asym_sel.should_grow(params, log_diff))
        self.assertTrue(sym_sel.should_grow(params, log_diff))
        self.assertTrue(det_sym_sel.should_grow(params, log_diff))
        self.assertFalse(asym_sel.should_shrink(params, log_diff))
        self.assertFalse(det_asym_sel.should_shrink(params, log_diff))
        self.assertFalse(sym_sel.should_shrink(params, log_diff))
        self.assertFalse(det_sym_sel.should_shrink(params, log_diff))


    def test_max_n_iter_respected(self):
        kernel_class = autorwmh.AutoRWMH
        rng_key = jax.random.key(90)
        for max_n_iter in range(1,4):
            rng_key, run_key = jax.random.split(rng_key)
            kernel = kernel_class(
                testutils.toy_unid,
                selector=selectors.DeterministicSymmetricSelector(
                    max_n_iter=max_n_iter
                ),
                init_base_step_size = 100.0 # big number
            )

            # just need this to init the state
            mcmc = MCMC(kernel, num_warmup=0, num_samples=1, progress_bar=False)
            mcmc.run(run_key, 100, n_heads=50)
            kernel = mcmc.sampler
            state = mcmc.last_state

            # check n iters are bounded
            state = kernel.update_log_densities(state) # should be ok but just in case
            exponent = kernel.auto_step_size(state)[-1]
            self.assertLessEqual(jnp.abs(exponent), max_n_iter)


    # fixed selector preserves the initial base step size
    def test_fixed_step_size_preserved(self):
        init_val = jnp.array([1., 2.])
        step_key, run_key = jax.random.split(jax.random.key(54))
        init_base_step_size = jax.random.exponential(step_key)
        kernel = autorwmh.AutoRWMH(
            potential_fn=testutils.gaussian_potential,
            init_base_step_size = init_base_step_size,
            selector=selectors.FixedStepSizeSelector()
        )
        n_warmup, n_keep = utils.split_n_rounds(10)
        mcmc = MCMC(
            kernel, num_warmup=n_warmup, num_samples=n_keep, progress_bar=False
        )
        mcmc.run(run_key, init_params=init_val)
        self.assertTrue(mcmc.last_state.base_step_size == init_base_step_size)


    def test_dual_avg_selector(self):
        rng_key = jax.random.key(4)
        n_rounds = 3
        init_base_step_size = 3.14
        n_warmup, _ = utils.split_n_rounds(n_rounds)
        model, model_args, model_kwargs = testutils.make_eight_schools()
        rng_key, run_key = jax.random.split(rng_key)
        selector = selectors.DualAveragingSelector()

        # check long run val is set to match the class of the kernel
        self.assertIsNone(selector.target_ap)
        kernel = autorwmh.AutoRWMH(
            model,
            selector = selector,
            init_base_step_size = init_base_step_size
        )
        self.assertEqual(kernel.selector.target_ap, 0.234)

        # check initialization
        state = kernel.init(run_key, n_warmup, None, model_args, model_kwargs)
        init_long_run_val=jnp.log(state.base_step_size)
        self.assertNotAlmostEqual(
            state.round_stats.step_size_stats.long_run_val, init_long_run_val
        )

        # run 1st step
        state = kernel.sample(state, model_args, model_kwargs)
        self.assertAlmostEqual(
            # the init base step size is used in the 1st step
            state.round_stats.step_size_stats.mean_step_size,
            init_base_step_size
        )
        self.assertEqual(
            # in the 1st step of the round, the long run val is set to the log
            # of the init base step size
            state.round_stats.step_size_stats.long_run_val,
            init_long_run_val
        )

        # run 2nd step, which is the end of the 1st round
        state = kernel.sample(state, model_args, model_kwargs)
        prev_round_mean_step_size = state.base_step_size
        log_prev_round_mean_step_size = jnp.log(prev_round_mean_step_size)

        # run 3rd step, which is the 1st step of the 2nd round
        state = kernel.sample(state, model_args, model_kwargs)
        self.assertAlmostEqual(
            # the prev average is used in the 1st step of the new round
            state.round_stats.step_size_stats.mean_step_size,
            prev_round_mean_step_size
        )
        self.assertEqual(
            # the long run value is adapted to the log the previous round
            # average step size
            state.round_stats.step_size_stats.long_run_val,
            log_prev_round_mean_step_size
        )

        # do two more steps in round 2
        for _ in range(2):
            state = kernel.sample(state, model_args, model_kwargs)
            self.assertEqual(
                # long run value is unchanged
                state.round_stats.step_size_stats.long_run_val,
                log_prev_round_mean_step_size
            )

        # do last adaptive step, capture end of round values
        state = kernel.sample(state, model_args, model_kwargs)
        self.assertAlmostEqual(
            # long run value is reset
            state.round_stats.step_size_stats.long_run_val,
            0
        )
        prev_round_mean_step_size = state.base_step_size
        log_prev_round_mean_step_size = jnp.log(prev_round_mean_step_size)

        # do a couple of steps that belong to the last (thus non-adaptive) round
        for _ in range(3):
            state = kernel.sample(state, model_args, model_kwargs)
            self.assertAlmostEqual(
                # the prev average is used as the base step size from now on
                prev_round_mean_step_size, state.base_step_size
            )
            self.assertAlmostEqual(
                # the dual-avg fields are not updated anymore
                state.round_stats.step_size_stats.long_run_val,
                0
            )




if __name__ == '__main__':
    unittest.main()