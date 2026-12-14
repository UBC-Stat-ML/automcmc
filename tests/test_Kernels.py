from tests import utils as testutils

from functools import partial
import unittest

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

def is_slicer_with_non_default_selector(kernel_class, sel):
    return (
        isinstance(kernel_class, type) and
        issubclass(kernel_class, slicer.SliceSampler) and
        (sel is not selectors.SymmetricSelector)
    )

def is_autopcn_with_non_default_selector(kernel_class, sel):
    return (
        isinstance(kernel_class, type) and
        kernel_class is autopcn.AutoPCN and
        sel is not selectors.MaxEJDSelector
    )

def is_irrelevant_combination(kernel_class, sel):
    return (
        is_slicer_with_non_default_selector(kernel_class, sel) or
        is_autopcn_with_non_default_selector(kernel_class, sel)
    )

# sequentially sample multiple times, discard intermediate states
def loop_sample(kernel, n_refresh, kernel_state):
    return lax.scan(
        lambda state, _: (kernel.sample(state,(),{}), None),
        kernel_state,
        length=n_refresh
    )[0]

class TestKernels(unittest.TestCase):

    TESTED_KERNELS = (
        autorwmh.AutoRWMH,
        autohmc.AutoMALA,
        autohmc.AutoHMC,
        autopcn.AutoPCN,
        slicer.HitAndRunSliceSampler,
    )

    TESTED_PRECONDITIONERS = (
        preconditioning.IdentityDiagonalPreconditioner(),
        preconditioning.FixedDiagonalPreconditioner(),
        preconditioning.FixedDensePreconditioner()
    )

    TESTED_SELECTORS = (
        selectors.SymmetricSelector,
        selectors.DeterministicSymmetricSelector,
        selectors.MaxEJDSelector,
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
            if (
                isinstance(kernel_class, type) and
                issubclass(kernel_class, slicer.SliceSampler) # not involutive
                ):
                continue
            for prec in self.TESTED_PRECONDITIONERS:
                for sel in self.TESTED_SELECTORS:
                    if kernel_class is autopcn.AutoPCN and sel is not selectors.MaxEJDSelector:
                        continue
                    with self.subTest(kernel_class=kernel_class, prec_type=type(prec), sel_type=sel):
                        print(f"kernel_class={kernel_class}, prec_type={type(prec)}, sel_type={sel}")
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

                        # apply involution
                        s = mcmc.last_state
                        step_size = s.base_step_size/4 # avoid dealing with HMC flying off to infty
                        s_one = kernel.involution(step_size, s)

                        # check buffers are all updated
                        self.assertTrue(
                            p_compare_mappings(
                                s_one,
                                kernel.update_log_joint(s_one)
                            )
                        )

                        # apply involution again and check against initial state
                        s_two = kernel.involution(step_size, s_one)
                        self.assertTrue(p_compare_mappings(s, s_two))


    # invariance test on multivariate normals
    # runs independent chains using vectorized MCMC initialized from the target
    # and checks that the final state is still distributed as target
    def test_invariance(self):
        dim = 4
        n_warmup, n_refresh = utils.split_n_rounds(10)
        n_samples = n_refresh
        pval_threshold = 0.001
        rng_key = random.key(2)
        max_n_iters = (1, 2**20)

        # make correlated target
        S = testutils.make_const_off_diag_corr_mat(dim, 0.8)
        L = jax.lax.linalg.cholesky(S)
        U = jax.lax.linalg.triangular_solve(
            L,
            jnp.identity(S.shape[-1]),
            transpose_a=True,
            lower=True
        )
        def corr_target(x):
            x_std = jnp.dot(x, U)
            return 0.5*jnp.dot(x_std, x_std)

        # draw initial values
        true_means = (2., 0.)
        true_sds = (jnp.sqrt(0.5), 1.0)
        rng_key, iso_key, corr_key = jax.random.split(rng_key, 3)
        init_values = (
            true_means[0] + true_sds[0]*random.normal(iso_key, (n_samples,dim)),
            jnp.inner(random.normal(corr_key, (n_samples,dim)), L)
        )
        targets = (testutils.gaussian_potential, corr_target)
        for i,target in enumerate(targets):
            true_mean = true_means[i]
            true_sd = true_sds[i]
            target = targets[i]
            init_val = init_values[i]
            for kernel_class in self.TESTED_KERNELS:
                for prec in self.TESTED_PRECONDITIONERS:
                    for sel in self.TESTED_SELECTORS:
                        if is_irrelevant_combination(kernel_class, sel):
                            print(
                                "Skipping irrelevant combination: kernel_class="
                                f"{kernel_class} + sel={sel}"
                            )
                            continue
                        for max_n_iter in max_n_iters:
                            # only do one for non autostep
                            if (
                                isinstance(kernel_class, type) and
                                (not issubclass(kernel_class, autostep.AutoStep)) and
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

                                # reset the kernel state to the init val sampled from the target
                                # need to update log joint buffers too
                                in_axes = automcmc.in_axes_builder(mcmc.last_state)
                                kernel_state = jax.vmap(
                                    kernel.update_log_joint,
                                    in_axes=(in_axes,),
                                    out_axes=in_axes
                                )(mcmc.last_state.replace(x=init_val))

                                # refresh the states using mcmc, extract only first dim
                                mcmc_samples = loop_sample(kernel, n_refresh, kernel_state).x[:,0]

                                # standardize and compute KS test pvalue for the first dim
                                std_mcmc_samples = (mcmc_samples - true_mean)/true_sd
                                ks_res = stats.ks_1samp(std_mcmc_samples, stats.norm.cdf)
                                print(f"pvalue={ks_res.pvalue}")
                                self.assertGreater(ks_res.pvalue, pval_threshold)

    # test online stats
    # note: currently only tests kernels using the diagonal precond, but the
    # `test_preconditioning` file runs tests using both
    def test_online_stats(self):
        init_val = jnp.array([1., 2.])
        rng_key = random.key(23)
        true_mean = 2.
        true_var = 0.5
        true_sd = jnp.sqrt(true_var)
        n_rounds = 14
        n_warmup, n_keep = utils.split_n_rounds(n_rounds)
        tol = 0.2
        for kernel_class in self.TESTED_KERNELS:
            # AutoPCN not working
            if kernel_class is autopcn.AutoPCN:
                continue
            for sel in self.TESTED_SELECTORS:
                if is_irrelevant_combination(kernel_class, sel):
                    print("Skipping irrelevant combination: kernel_class="
                            f"{kernel_class} + sel={sel}")
                    continue
                with self.subTest(kernel_class=kernel_class, sel_type=sel):
                    print(f"kernel_class={kernel_class}, sel_type={sel}")
                    rng_key, run_key = random.split(rng_key)
                    kernel = kernel_class(
                        potential_fn=testutils.gaussian_potential,
                        selector=sel()
                    )
                    mcmc = MCMC(kernel, num_warmup=n_warmup, num_samples=n_keep, progress_bar=False)
                    mcmc.run(run_key, init_params=init_val)
                    state = mcmc.last_state
                    counters = state.counters
                    round_stats = state.round_stats
                    self.assertEqual(counters.n_samples, n_warmup+n_keep)
                    self.assertEqual(counters.round_step, n_keep)
                    self.assertEqual(n_keep, jnp.shape(mcmc.get_samples())[0])
                    var_tril_factor = state.base_precond_state.var_tril_factor
                    self.assertTrue(
                        jnp.allclose(var_tril_factor, true_sd, atol=tol, rtol=tol),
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


    def test_numpyro_model(self):
        rng_key = random.key(9)
        tol = 0.1
        n_rounds = 13
        n_warmup, n_keep = utils.split_n_rounds(n_rounds)
        for kernel_class in self.TESTED_KERNELS:
            # AutoPCN does not work
            if kernel_class is autopcn.AutoPCN:
                continue
            for prec in self.TESTED_PRECONDITIONERS:
                for sel in self.TESTED_SELECTORS:
                    # not working here
                    if sel is selectors.DeterministicSymmetricSelector:
                        continue

                    if is_irrelevant_combination(kernel_class, sel):
                        print("Skipping irrelevant combination: kernel_class="
                                f"{kernel_class} + sel={sel}")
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
                            testutils.toy_unid,
                            selector=sel(),
                            preconditioner = prec
                        )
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
