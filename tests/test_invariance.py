from tests import utils as testutils

import unittest
from itertools import product
from functools import partial

from scipy import stats

import jax
from jax import lax
from jax import random
from jax import numpy as jnp

from numpyro.infer import MCMC

from automcmc import autostep,autohmc,autorwmh,slicer, autopcn
from automcmc import preconditioning
from automcmc import selectors
from automcmc import automcmc
from automcmc import utils


# sequentially sample multiple times, discard intermediate states
def loop_sample(kernel, n_refresh, kernel_state):
    return lax.scan(
        lambda state, _: (kernel.sample(state,(),{}), None),
        kernel_state,
        length=n_refresh
    )[0]


# Invariance is the least we can guarantee so all the combinations should be
# tested here
class TestInvariance(unittest.TestCase):

    TESTED_KERNELS = (
        autorwmh.AutoRWMH,
        autohmc.AutoMALA,
        autohmc.AutoHMC,
        autopcn.AutoPCN,
        slicer.DeterministicScanSliceSampler,
        slicer.HitAndRunSliceSampler,
    )

    TESTED_PRECONDITIONERS = (
        preconditioning.IdentityDiagonalPreconditioner(),
        preconditioning.FixedDiagonalPreconditioner(),
        preconditioning.FixedDensePreconditioner()
    )

    TESTED_SELECTORS = (
        selectors.FixedStepSizeSelector,
        selectors.AsymmetricSelector,
        selectors.SymmetricSelector,
        selectors.DeterministicAsymmetricSelector,
        selectors.DeterministicSymmetricSelector,
        selectors.MaxEJDSelector,
        selectors.DualAveragingSelector
    )

    def test_involution(self):
        init_val = jnp.array([1., 2.])
        tol = 1e-3
        p_compare_mappings = partial(
            testutils.compare_mappings, atol=tol, rtol=tol
        )
        n_warmup = utils.split_n_rounds(10)[0]
        rng_key = random.key(321)
        for kernel_class in self.TESTED_KERNELS:
            if not isinstance(kernel_class(), autostep.AutoStep):
                # filter non-involutive
                continue

            for prec in self.TESTED_PRECONDITIONERS:
                for sel in self.TESTED_SELECTORS:
                    if testutils.is_autopcn_with_non_default_selector(
                        kernel_class, sel
                    ):
                        continue

                    with self.subTest(
                        kernel_class=kernel_class,
                        prec_type=type(prec),
                        sel_type=sel
                    ):
                        print(
                            f"kernel_class={kernel_class}, "
                            f"prec_type={type(prec)}, "
                            f"sel_type={sel}"
                        )
                        rng_key, run_key = random.split(rng_key)
                        kernel = kernel_class(
                            potential_fn=testutils.gaussian_potential,
                            selector=sel(),
                            preconditioner = prec
                        )

                        # run warmup to adapt any adaptable values
                        mcmc = MCMC(
                            kernel,
                            num_warmup=n_warmup,
                            num_samples=1,
                            progress_bar=False
                        )
                        mcmc.run(run_key, init_params=init_val)
                        s = mcmc.last_state
                        step_size = s.base_step_size/4 # avoid dealing with HMC flying off to infty

                        for _ in range(32):
                            # randomize
                            s = kernel.update_log_densities(kernel.refresh_aux_vars(s))

                            # apply involution
                            s_one = kernel.involution(step_size, s)

                            # check buffers are all updated
                            self.assertTrue(
                                p_compare_mappings(
                                    s_one,
                                    kernel.update_log_densities(s_one)
                                )
                            )

                            # apply involution again and check against initial state
                            s_two = kernel.involution(step_size, s_one)
                            self.assertTrue(p_compare_mappings(s, s_two))



    # invariance test on multivariate normals
    # runs independent chains using vectorized MCMC initialized from the target
    # and checks that the final state is still distributed as target
    # Uses KS 1-sample test with threshold calibrated using the original sample
    def test_invariance(self):
        dim = 4
        n_warmup, n_samples = utils.split_n_rounds(10)
        n_refresh = 128
        rng_key = random.key(2)
        max_n_iters = (1, 2**20)

        # make correlated target
        S = testutils.make_const_off_diag_corr_mat(dim, 0.8)
        true_prec_state = preconditioning.preconditioner_state_from_moments(
            jnp.zeros(dim), S
        )

        def corr_target(x):
            x_std = jnp.dot(x, true_prec_state.inv_var_triu_factor)
            return 0.5*jnp.dot(x_std, x_std)

        # draw initial values
        true_means = (2., 0.)
        true_sds = (jnp.sqrt(0.5), 1.0)
        rng_key, iso_key, corr_key = jax.random.split(rng_key, 3)
        init_values = (
            true_means[0] + true_sds[0]*random.normal(iso_key, (n_samples,dim)),
            jnp.inner(
                random.normal(corr_key, (n_samples,dim)),
                true_prec_state.var_tril_factor
            )
        )
        targets = (testutils.gaussian_potential, corr_target)
        for i,target in enumerate(targets):
            true_mean = true_means[i]
            true_sd = true_sds[i]
            target = targets[i]
            init_val = init_values[i]

            # calibrate KS statistic threshold using sample
            ks_res = stats.ks_1samp(
                (init_val-true_means[i])/true_sds[i], stats.norm.cdf
            )
            ks_stat_threshold = 2*ks_res.statistic.max()
            print(f"Target {i} --> KS stat threshold: {ks_stat_threshold}")
            for kernel_class, prec, sel in product(
                self.TESTED_KERNELS,
                self.TESTED_PRECONDITIONERS,
                self.TESTED_SELECTORS
                ):
                if testutils.is_irrelevant_combination(kernel_class, sel, prec):
                    print(
                        "Skipping irrelevant combination"
                        f"{(kernel_class, sel, prec)}"
                    )
                    continue

                for max_n_iter in max_n_iters:
                    # only do one for non autostep
                    if (
                        not isinstance(kernel_class(), autostep.AutoStep) and
                        max_n_iter != max_n_iters[0]
                    ):
                        continue

                    # no limit implemented yet for this selector
                    if sel is selectors.MaxEJDSelector and max_n_iter != max_n_iters[0]:
                        continue

                    with self.subTest(
                        target_id=i,
                        kernel_class=kernel_class,
                        prec_type=type(prec),
                        sel_type=sel,
                        max_n_iter=max_n_iter
                    ):
                        print(
                            f"target={i}, kernel_class={kernel_class} ",
                            f"prec_type={type(prec)}, sel_type={sel} ",
                            f"max_n_iter={max_n_iter}"
                        )

                        # initialize a kernel state with warmup to tune parameters
                        kernel = kernel_class(
                            potential_fn=target,
                            selector=sel(max_n_iter=max_n_iter),
                            preconditioner = prec
                        )
                        rng_key, mcmc_key = jax.random.split(rng_key)
                        mcmc = MCMC(
                            kernel,
                            num_warmup=n_warmup,
                            num_samples=1, # note: num_samples = 0 fails.
                            num_chains=n_samples,
                            chain_method="vectorized",
                            progress_bar=False,
                        )
                        mcmc.run(mcmc_key, init_params=init_val)

                        # for loop sampling, adaptation must be off
                        kernel.adapt_rounds = 0

                        # reset the kernel state to the init val sampled from
                        # the target. need to update log joint buffers too
                        in_axes = automcmc.in_axes_builder(mcmc.last_state)
                        kernel_state = jax.vmap(
                            kernel.update_log_prior_log_lik,
                            in_axes=(in_axes,),
                            out_axes=in_axes
                        )(mcmc.last_state.replace(x=init_val))

                        # refresh the states using mcmc
                        mcmc_samples = loop_sample(kernel, n_refresh, kernel_state).x

                        # standardize and compute KS test pvalue for the first dim
                        std_mcmc_samples = (mcmc_samples - true_mean)/true_sd
                        ks_res = stats.ks_1samp(std_mcmc_samples, stats.norm.cdf)
                        print(f"max(statistic)={ks_res.statistic.max()}")
                        print(f"min(pvalue)={ks_res.pvalue.min()}")
                        print()
                        self.assertLess(ks_res.statistic.max(), ks_stat_threshold)


if __name__ == '__main__':
    unittest.main()
