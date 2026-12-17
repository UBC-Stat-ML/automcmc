import jax
from jax import numpy as jnp
from jax import random
from jax.typing import ArrayLike

import chex

from automcmc import autostep
from automcmc import tempering
from automcmc import utils

@chex.dataclass(frozen=True)
class AutoHMCState(autostep.AutoStepState):
    """
    Extends :class:`autostep.AutoStepState` to keep track of the gradient of
    the tempered potential.
    """

    log_prior_grad_flat: ArrayLike | None = None
    """
    Flattened gradient of the log-prior density of :attr:`x`. Includes possible
    log-abs-det-jac values associated with transformations to unconstrained
    space.
    """

    log_lik_grad_flat: ArrayLike | None = None
    """Flattened gradient of the log-likelihood of :attr:`x`."""

    @property
    def grad_flat(self) -> jax.Array:
        """
        Flattened gradient of the tempered potential at location :attr:`x` and
        inverse temperature :attr:`inv_temp`.
        """
        # can reuse the same function which is naturally vectorized
        return tempering.tempered_potential_from_logprior_and_loglik(
            self.log_prior_grad_flat, self.log_lik_grad_flat, self.inv_temp
        )


##############################################################################
# leapfrog (velocity Verlet) integrator
# The update is
# 	p* = p  - (eps/2)grad(U)(x)
# 	x' = x  + eps M^{-1}p*
# 	p' = p* - (eps/2)grad(U)(x')
# Let L lower triangular such that
#   M = LL^T
# If y ~ N(0,I), then
#   p = Ly ~ N(0,M)
# Working in this space requires
#   - Getting L=chol(M) and M^{-1}= [L^{-1}]^T [L^{-1}]
#   - At each step we need 3 matrix ops:
#       1) Sampling p = Ly
#       2) kinetic energy eval: [L^{-1}p]^T [L^{-1}p]
#       3) For each leapfrog, a single matop (M^{-1}p)
# The alternative is to work with y:=L^{-1}p, which gives the updates
# 	y* = y  - (eps/2)L^{-1}grad(U)(x)
# 	x' = x  + eps (L^T)^{-1}y
# 	y' = y* - (eps/2)L^{-1}grad(U)(x')
# This means we need
#   - To get L^{-1} and (L^{-1})^T
#   - No matrix ops outside leapfrog
#   - ...but 3 O(d^2) ops for every LF step!
# So this is too expensive.
#
# Note: when M = S^{-1}, with S=Cov(x). Clearly, M^{-1}=S. But also,
#   S = LL^T <=> M = S^{-1} = (L^T)^{-1}L^{-1} = UU^T
# where U := (L^T)^{-1}. This solve is O(d^2) because L^T is upper triangular,
# which also means that U is also upper triangular. Then we have
#   p = Uy ~ N(0,M)
# Hence, we need S (no-op as this is directly estimated) and U.
##############################################################################

def velocity_step(
        state: AutoHMCState,
        int_time: ArrayLike
    ) -> AutoHMCState:
    """
    Perform the velocity/momentum update of the leapfrog integrator.

    .. warning:: Log density buffers are stale after this!

    :param state: current state.
    :param int_time: integration time.
    :return: updated state (with stale log density buffers).
    """
    return state.replace(
        p_flat = state.p_flat - int_time * state.grad_flat
    )


def precondition_momentum(state: AutoHMCState) -> jax.Array:
    M_inv = state.precond_state.var
    p_flat = state.p_flat
    return M_inv @ p_flat if jnp.ndim(M_inv) == 2 else M_inv * p_flat


def position_step(
        state: AutoHMCState,
        int_time: ArrayLike,
    ) -> AutoHMCState:
    """
    Perform the position update of the leapfrog integrator.

    .. warning:: Log density and gradient buffers are stale after this!

    :param state: current state.
    :param int_time: integration time.
    :return: updated state (with stale log density and gradient buffers).
    """
    x_flat, unravel_fn = jax.flatten_util.ravel_pytree(state.x)
    return state.replace(
        x = unravel_fn(x_flat + int_time * precondition_momentum(state))
    )


class AutoHMC(autostep.AutoStep):

    def __init__(
            self,
            *args,
            n_leapfrog_steps=32,
            forward_mode_ad=False,
            **kwargs
        ):
        assert n_leapfrog_steps > 0
        super().__init__(*args, **kwargs)
        self.n_leapfrog_steps = n_leapfrog_steps
        self.forward_mode_ad = forward_mode_ad
        self.state_class = AutoHMCState


    # compute kinetic energy
    # autoHMC works in "momentum" convention -- i.e., p_flat ~ N(0,M) -- as
    # opposed to the "velocity" convention used by e.g. autoRWMH.
    # This is to minimize the number of matrix operations per leapfrog step.
    def kinetic_energy_fn(self, state):
        prec_p_flat = precondition_momentum(state)
        return 0.5*jnp.dot(prec_p_flat, state.p_flat)


    def update_log_prior_log_lik(
            self,
            state: AutoHMCState,
        ) -> AutoHMCState:
        """
        Specialized update of log density functions that also computes
        gradients using a single function call.

        :param state: Current state.
        :return: Updated state.
        """
        # get logprior and loglik along with their corresponding gradients in
        # pytree form
        (
            (log_prior, log_lik),
            (tree_grad_log_prior, tree_grad_log_lik)
        ) = utils.value_and_jac(
            self.logprior_and_loglik,
            jac_fn=jax.jacfwd if self.forward_mode_ad else jax.jacrev
        )(state.x)

        # flatten gradients
        log_prior_grad_flat = jax.flatten_util.ravel_pytree(
            tree_grad_log_prior
        )[0]
        log_lik_grad_flat = jax.flatten_util.ravel_pytree(tree_grad_log_lik)[0]

        # replace state with updated values and return
        return state.replace(
            log_prior = log_prior,
            log_lik = log_lik,
            log_prior_grad_flat = log_prior_grad_flat,
            log_lik_grad_flat = log_lik_grad_flat
        )


    def refresh_aux_vars(self, state: AutoHMCState) -> AutoHMCState:
        # use parent method to possibly randomize the preconditioner and draw
        # selector parameters
        state = super().refresh_aux_vars(state)

        # sample momentum
        rng_key, p_key = jax.random.split(state.rng_key)
        v_flat = random.normal(p_key, jnp.shape(state.p_flat))
        U = state.precond_state.inv_var_triu_factor
        p_flat = U @ v_flat if jnp.ndim(U) == 2 else U * v_flat
        return state.replace(rng_key = rng_key, p_flat = p_flat)


    def involution(
            self,
            step_size: ArrayLike,
            state: AutoHMCState
        ) -> AutoHMCState:

        # inner loop function for full position and velocity updates
        def integrator_scan_body_fn(state, _):
            # update position and then gradient
            state = self.update_log_prior_log_lik(
                position_step(state, step_size)
            )

            # update velocity using the new gradient and return
            return velocity_step(state, step_size), None

        # first velocity half-step using the cached gradient at the current
        # position
        state = velocity_step(state, 0.5*step_size)

        # Loop full position and velocity leapfrog steps
        # Note: Slight modification from Neal's to avoid the "if" inside the
        # loop. In particular, MALA (n_leapfrog_steps=1) doesn't enter the loop
        state = jax.lax.scan(
            integrator_scan_body_fn,
            state,
            None,
            self.n_leapfrog_steps-1
        )[0]

        # final full position step with gradient update
        state = self.update_log_prior_log_lik(
            position_step(state, step_size)
        )

        # final half velocity step
        state = velocity_step(state, 0.5*step_size)

        # momentum flip, kinetic energy update, and return
        return self.update_kinetic_energy(
            state.replace(p_flat = -state.p_flat)
        )


## autoMALA alias
def AutoMALA(*args, **kwargs):
    return AutoHMC(n_leapfrog_steps=1, *args, **kwargs)
