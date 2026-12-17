import jax
from jax import numpy as jnp
from jax.typing import ArrayLike

from automcmc.autostep import AutoStepState, AutoStep

class AutoRWMH(AutoStep):
    """
    Implementation of AutoRWMH with Gaussian proposals.

    .. note: We set the auxiliary variable to velocity type, meaning its
       distribution is standard normal. This minimizes the number of matrix
       operations to 1, which is done inside the involution.
    """

    def refresh_aux_vars(self, state: AutoStepState) -> AutoStepState:
        # use parent method to possibly randomize the preconditioner and draw
        # selector parameters
        state = super().refresh_aux_vars(state)

        # sample velocity
        rng_key, p_key = jax.random.split(state.rng_key)
        p_flat = jax.random.normal(p_key, jnp.shape(state.p_flat))
        return state.replace(rng_key = rng_key, p_flat = p_flat)

    def involution(
            self,
            step_size: ArrayLike,
            state: AutoStepState
        ) -> AutoStepState:
        precond_state = state.precond_state
        x_flat, unravel_fn = jax.flatten_util.ravel_pytree(state.x)

        if jnp.ndim(precond_state.var_tril_factor) == 2:
            prec_p_flat = precond_state.var_tril_factor @ state.p_flat
        else:
            prec_p_flat = precond_state.var_tril_factor * state.p_flat

        x_new = unravel_fn(x_flat + step_size * prec_p_flat)
        return self.update_log_densities(
            state.replace(x = x_new, p_flat = -state.p_flat)
        )

