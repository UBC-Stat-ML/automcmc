from tests import utils as testutils

from itertools import product, filterfalse
from functools import partial
import unittest

from jax import random
from jax import numpy as jnp

from numpyro.infer import MCMC

from automcmc import autohmc,autorwmh,slicer
from automcmc import preconditioning
from automcmc import selectors
from automcmc import utils


class TestKernels(unittest.TestCase):

    TESTED_KERNELS = (
        autorwmh.AutoRWMH,
        partial(autohmc.AutoHMC, n_leapfrog_steps=3), # avoid periodicity issue with Gaussian test
        slicer.HitAndRunSliceSampler,
    )

    TESTED_PRECONDITIONERS = (
        preconditioning.IdentityDiagonalPreconditioner(),
        preconditioning.FixedDiagonalPreconditioner(),
        preconditioning.FixedDensePreconditioner()
    )

    TESTED_SELECTORS = (
        selectors.SymmetricSelector(),
        selectors.MaxEJDSelector(),
        selectors.DualAveragingSelector(),
    )


    # test online stats
    # note: currently only tests kernels using the diagonal precond, but the
    # `test_preconditioning` file runs tests using both
    def test_online_stats(self):
        init_val = jnp.array([1., 2.])
        rng_key = random.key(23)
        true_mean = 2.
        true_var = 0.5
        true_sd = jnp.sqrt(true_var)
        n_rounds = 11
        n_warmup, n_keep = utils.split_n_rounds(n_rounds)
        tol = 0.1
        for kernel_class, prec, sel in product(
            self.TESTED_KERNELS,
            filterfalse(preconditioning.is_dense, self.TESTED_PRECONDITIONERS),
            self.TESTED_SELECTORS
            ):
            if testutils.is_irrelevant_combination(kernel_class, type(sel), prec):
                continue

            if (
                isinstance(kernel_class(), autohmc.AutoHMC) and
                not isinstance(prec, preconditioning.IdentityDiagonalPreconditioner)
            ):
                # resonance is breaking the test
                continue

            with self.subTest(
                kernel_class=kernel_class,
                prec_type=prec,
                sel_type=sel
                ):
                print(
                    f"\nkernel_class={kernel_class}, "
                    f"prec={prec}, "
                    f"sel={sel}"
                )
                rng_key, run_key = random.split(rng_key)
                kernel = kernel_class(
                    potential_fn=testutils.gaussian_potential,
                    selector=sel,
                    preconditioner = prec
                )
                if isinstance(sel, selectors.DualAveragingSelector):
                    print(f"Dual avg target ap: {kernel.selector.target_ap}")

                mcmc = MCMC(
                    kernel,
                    num_warmup=n_warmup,
                    num_samples=n_keep,
                    progress_bar=False
                )
                mcmc.run(run_key, init_params=init_val)
                mcmc.print_summary()
                state = mcmc.last_state
                counters = state.counters
                round_stats = state.round_stats
                self.assertEqual(counters.n_samples, n_warmup+n_keep)
                self.assertEqual(counters.round_step, n_keep)
                self.assertEqual(n_keep, jnp.shape(mcmc.get_samples())[0])
                var_tril_factor = state.base_precond_state.var_tril_factor
                self.assertTrue(
                    # NB: these factors are computed from regularized versions
                    # of the sample variance, so they can differ from the truth
                    # by a substantially bigger margin than the raw sample_var
                    jnp.allclose(var_tril_factor, true_sd, rtol=3*tol),
                    msg=f"var_tril_factor={var_tril_factor} but true_sd={true_sd}"
                )
                self.assertTrue(
                    jnp.allclose(round_stats.sample_mean, true_mean, rtol=tol),
                    msg=f"sample_mean={round_stats.sample_mean} but true_mean={true_mean}"
                )
                sample_sd = jnp.sqrt(round_stats.sample_var)
                self.assertTrue(
                    jnp.allclose(sample_sd, true_sd, rtol=tol, atol=tol),
                    msg=f"sample_sd={sample_sd} but true_sd={true_sd}"
                )


    def test_numpyro_toy_unid(self):
        rng_key = random.key(1)
        tol = 0.1
        n_rounds = 13
        n_warmup, n_keep = utils.split_n_rounds(n_rounds)
        for kernel_class, prec, sel in product(
            self.TESTED_KERNELS,
            self.TESTED_PRECONDITIONERS,
            self.TESTED_SELECTORS
            ):
            if testutils.is_irrelevant_combination(
                kernel_class, type(sel), prec
                ):
                print(
                    "Skipping irrelevant combination: kernel_class="
                    f"{(kernel_class, sel, prec)}"
                )
                continue

            with self.subTest(
                kernel_class=kernel_class,
                prec=prec,
                sel=sel
                ):
                print(
                    f"kernel_class={kernel_class}, "
                    f"prec_type={type(prec)}, "
                    f"sel_type={type(sel)}"
                )
                rng_key, run_key = random.split(rng_key)
                kernel = kernel_class(
                    testutils.toy_unid,
                    selector=sel,
                    preconditioner = prec
                )
                if isinstance(sel, selectors.DualAveragingSelector):
                    print(f"Dual avg target ap: {kernel.selector.target_ap}")

                mcmc = MCMC(
                    kernel,
                    num_warmup=n_warmup,
                    num_samples=n_keep,
                    progress_bar=False
                )
                mcmc.run(run_key, 100, n_heads=50)
                round_stats = mcmc.last_state.round_stats
                samples = mcmc.get_samples()
                max_grd, min_ess = testutils.extremal_diagnostics(mcmc)
                print(
                    f'max(rhat)={max_grd}\t'
                    f'min(ess)={min_ess}\t'
                    f'base_step_size={mcmc.last_state.base_step_size}\t'
                    f'mean_acc_prob={round_stats.mean_acc_prob}\t'
                    f'rev_rate={round_stats.rev_rate}\n'
                )
                self.assertGreater(round_stats.mean_acc_prob, 0.01)
                self.assertGreaterEqual(
                    round_stats.rev_rate, round_stats.mean_acc_prob
                )
                self.assertLess(max_grd, 1+tol)
                self.assertGreater(min_ess, 16)
                self.assertAlmostEqual(samples["p1"].mean(), 0.71, delta=tol)
                self.assertAlmostEqual(samples["p2"].mean(), 0.71, delta=tol)
                mean_p_prod = (samples["p1"] * samples["p2"]).mean()
                self.assertAlmostEqual(mean_p_prod, 0.5, delta=tol)



if __name__ == '__main__':
    unittest.main()
