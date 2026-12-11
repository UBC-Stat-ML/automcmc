from tests import utils as testutils
import unittest
import jax
from jax import random
from jax import numpy as jnp

from automcmc import autopcn, preconditioning

def std_normal(x):
    return 0.5*jnp.dot(x,x)

class TestAutoPCN(unittest.TestCase):

    def test_autopcn(self):
        # make a correlated Gaussian target
        S = testutils.make_const_off_diag_corr_mat(3, 0.99)
        L = jax.lax.linalg.cholesky(S)
        U = jax.lax.linalg.triangular_solve(
            L,
            jnp.identity(S.shape[-1]),
            transpose_a=True,
            lower=True
        )
        def corr_normal(x):
            x_std = jnp.dot(x, U) # == U.T @ x
            return 0.5*jnp.dot(x_std,x_std)

        rng_key = random.key(1)
        for p in (std_normal, corr_normal):
            rng_key, init_key, mcmc_key = random.split(rng_key, 3)
            init_params = random.normal(init_key, S.shape[0])
            if p is corr_normal:
                prec = preconditioning.FixedDensePreconditioner()
                init_params = L @ init_params
            else:
                prec = preconditioning.FixedDiagonalPreconditioner()
            kernel = autopcn.AutoPCN(potential_fn=p, preconditioner=prec)
            init_state = kernel.init(mcmc_key, 0, init_params, (), {})

            # test the ideal case in the correlated case, where the moments are
            # known exactly
            if p is corr_normal:
                init_state = init_state.replace(
                    base_precond_state = preconditioning.PreconditionerState(
                        mean = jnp.zeros_like(init_params),
                        var = S,
                        var_tril_factor = L,
                        inv_var_triu_factor= U
                    )
                )

                # recompute kinetic energy and log joint buffers
                init_state = kernel.update_log_joint_only_momentum(
                    kernel.refresh_aux_vars(init_state)
                )

            # check buffers versus full recompute
            self.assertTrue(
                testutils.compare_mappings(
                    init_state,
                    kernel.update_log_joint(init_state)
                )
            )

            # check step size lattice respects the limits
            step_sizes = kernel.step_size(1.0, jnp.arange(-20,21))
            self.assertTrue(
                jnp.all(jnp.logical_and(step_sizes>0, step_sizes<jnp.pi))
            )

            # test invariance of the log joint under rotations when target is
            # Gaussian and the preconditioner matches exactly
            def vmap_fn(eps):
                sn = kernel.involution(eps,init_state)
                return jnp.array(
                    (
                        sn.log_prior,
                        -kernel.kinetic_energy_fn(sn),
                        sn.log_joint
                    )
                )
            logprobs = jax.vmap(vmap_fn)(step_sizes)
            self.assertTrue(
                jnp.allclose(logprobs[:,0]+logprobs[:,1], logprobs[:,-1])
            )
            self.assertTrue(
                jnp.allclose(logprobs[:,-1], logprobs[:,-1].mean(), rtol=0.001)
            )


if __name__ == '__main__':
    unittest.main()
