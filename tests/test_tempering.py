from tests import utils as testutils

import unittest
from functools import partial

import jax
from jax import random
from jax import numpy as jnp

from numpyro.infer import MCMC

from automcmc import autohmc
from automcmc import autorwmh
from automcmc import slicer
from automcmc import utils
from automcmc import tempering

class TestTempering(unittest.TestCase):

    TESTED_KERNELS = (
        autorwmh.AutoRWMH,
        autohmc.AutoMALA,
        partial(autohmc.AutoHMC, n_leapfrog_steps=2), # avoid periodicity issue with Gaussian test,
        slicer.HitAndRunSliceSampler,
        slicer.DeterministicScanSliceSampler
    )

    def test_no_nan_at_zero(self):
        p = tempering.tempered_potential_from_logprior_and_loglik(
            jnp.float32(0.2), jnp.float32(jnp.inf), jnp.float32(0)
        )
        self.assertFalse(jnp.isnan(p))


    def test_tempered_moments(self):
        n_rounds = 13
        atol=0.2
        rtol=0.1
        n_warmup, n_keep = utils.split_n_rounds(n_rounds) # translate rounds to warmup/keep
        model, model_args, model_kwargs = testutils.toy_conjugate_normal()
        rng_key = random.key(321453)
        for inv_temp in jnp.array([0., 0.25, 0.75, 1.0]):
            true_var = jnp.reciprocal(inv_temp + model_args[0]**(-2))
            true_sd = jnp.sqrt(true_var)
            true_mean = inv_temp * model_args[1][0] * true_var
            print(f"\ntrue_mean={true_mean}\ttrue_sd={true_sd}\n")
            for kernel_type in self.TESTED_KERNELS:
                with self.subTest(inv_temp=inv_temp, kernel_type=kernel_type):
                    print(f"inv_temp={inv_temp}, kernel_type={kernel_type}")
                    rng_key, mcmc_key = random.split(rng_key)
                    kernel = kernel_type(model, init_inv_temp=inv_temp)
                    mcmc = MCMC(
                        kernel,
                        num_warmup=n_warmup,
                        num_samples=n_keep,
                        progress_bar=False
                    )
                    mcmc.run(mcmc_key, *model_args, **model_kwargs)
                    mcmc.print_summary()
                    round_stats=mcmc.last_state.round_stats
                    self.assertTrue(
                        jnp.allclose(
                            round_stats.sample_mean,
                            true_mean,
                            atol=atol,
                            rtol=rtol
                        ),
                    )
                    sample_sd = jnp.sqrt(round_stats.sample_var)
                    self.assertTrue(
                        jnp.allclose(sample_sd, true_sd, atol=atol, rtol=rtol),
                    )

if __name__ == '__main__':
    unittest.main()
