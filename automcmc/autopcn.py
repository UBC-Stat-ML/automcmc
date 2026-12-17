import jax
from jax import numpy as jnp
from jax.typing import ArrayLike

import chex

from automcmc import autostep, selectors

@chex.dataclass(frozen=True)
class AutoPCNState(autostep.AutoStepState):
    """
    Extends :class:`autostep.AutoStepState` to keep track of the sign of theta.
    """

    sign: ArrayLike | None = None
    """
    Sign of the angular rotation (absolute value is identified with the
    AutoStep step size). Needed to have a proper involution.
    """


class AutoPCN(autostep.AutoStep):
    """
    Involutive implementation of a finite-dimensional preconditioned
    Crank-Nicolson sampler à la [1]. We do this by identifying the parameter
    of the AR1 proposal as the sine of an angle :math:`\\theta\\in(-\\pi,\\pi)`.
    This allows us to view the pCN proposal as a joint rotation of the position
    and the Gaussian variable, which is clearly involutive if we tack on an
    angle sign flip. Note that this technically increases the set of allowed
    proposals, as we can access linear combinations of the previous state and
    the Gaussian innovation that have negative coefficients. In this aspect,
    the method resembles the elliptical slice sampler [2].

    Another important difference with the approach in [1] is that, instead of
    assuming the prior is Gaussian and drawing directly from it, we track a
    normal approximation to the posterior distribution using the
    preconditioning machinery of `automcmc`. Now, while useful when it works,
    the learning of the target may catastrophically fail since the only
    randomness in the sampler arises from this approximation. For this reason,
    AutoPCN is **not recommended as a standalone sampler**. AutoPCN is intended
    as an exploration kernel for ensemble Monte Carlo methods, such as parallel
    tempering (as implemented in `nrpt`).

    .. note::
       For implementation purposes, we handle :math:`|\\theta|` with the step
       size, whereas :math:`sgn(\\theta)` is stored in the `sign`
       field of :class:`AutoPCNState`. Theoretically, this amounts to adding
       the sign to the state space of the underlying sampler (with `Unif{-1,1}`
       measure), while the abs value is handled as the autostep parameter.

       Note we randomize the sign inside :meth:`refresh_aux_vars` along with
       the proposal point. The kinetic energy is unaffected by the sign flip in
       the involution, because its distribution is uniform so it doesn't change
       the acceptance ratio.

    .. warning:: This class is still under development.

    .. rubric:: References

    [1] Cotter, S. L., Roberts, G. O., Stuart, A. M., & White, D. (2013).
    MCMC methods for functions: Modifying old algorithms to make them faster.
    *Statistical Science*, 424-446.

    [2] Murray, I., Adams, R., & MacKay, D. (2010). Elliptical slice sampling.
    In *Proceedings of the 13th AISTATS conference*, 541-548.
    """

    # switch the default selector
    def __init__(
            self,
            *args,
            selector = selectors.MaxEJDSelector(),
            **kwargs
        ):
        super().__init__(*args, selector=selector, **kwargs)
        self.state_class = AutoPCNState


    # compute kinetic energy for p ~ N(m, S). Recall that we have U s.t.
    #   UU^T = S^{-1}
    # So the kinetic energy is
    #   0.5 (p-m)^T S^{-1} (p-m) = 0.5 (p-m)^T(UU^T)(p-m) = 0.5 v^Tv
    # where v:=U^T(p-m), which is the actual variable we carry around
    # Note: we cannot skip this step like in AutoRWMH because the pCN
    # involution does affect the momentum variable.
    # Note: the sign of the angle is flipped in the involution, but its
    # distribution is uniform so it doesn't change the acceptance ratio.
    def kinetic_energy_fn(self, state):
        v_flat = state.p_flat
        return 0.5*jnp.dot(v_flat, v_flat)


    # sample p ~ N(m,S), where m and S are the approx posterior mean and
    # covariance, respectively. Equivalent to v~N(0,I) and p = m + Lv, with
    # LL^T = S. Thus, we instead draw v and store it in `p_flat`. Also resample
    # sign for the angle
    def refresh_aux_vars(self, state):
        # use parent method to possibly randomize the preconditioner and draw
        # selector parameters
        state = super().refresh_aux_vars(state)

        # sample point defining the ellipsis and sign
        rng_key, v_key, sign_key = jax.random.split(state.rng_key, 3)
        v_flat = jax.random.normal(v_key, state.p_flat.shape)
        sign = jax.random.choice(
            sign_key, jnp.array((-1,1), dtype = state.base_step_size.dtype)
        )
        return state.replace(
            rng_key = rng_key, p_flat = v_flat, sign = sign
        )


    # pCN as joint elliptical rotation (along circle in standardized space)
    # with final angle sign flip
    def involution(self, step_size, state):
        x_flat, unravel_fn = jax.flatten_util.ravel_pytree(state.x)
        v_flat = state.p_flat
        m, _, L, U = state.precond_state

        # standardize x
        dense = jnp.ndim(U) == 2
        x_flat_cen = x_flat-m
        x_flat_std = jnp.dot(x_flat_cen, U) if dense else U * x_flat_cen # jnp.dot(v, A) == A.T @ v

        # jointly rotate the standardized vectors
        theta = step_size * state.sign
        sin_theta, cos_theta = jnp.sin(theta), jnp.cos(theta)
        x_flat_std_new =  cos_theta*x_flat_std + sin_theta*v_flat
        v_flat_new     = -sin_theta*x_flat_std + cos_theta*v_flat

        # undo standardization
        x_flat_new = m + (L @ x_flat_std_new if dense else L * x_flat_std_new)

        # flip sign, update state, recompute log probs, and return
        return self.update_log_densities(
            state.replace(
                x = unravel_fn(x_flat_new),
                p_flat = v_flat_new,
                sign = -state.sign
            )
        )


    # map the integers into a lattice in (0,pi), such that
    #   1) exponent = 0 => |theta'| = |theta|
    #   2) exponent -> -inf => |theta'| -> 0
    #   3) exponent ->  inf => |theta'| -> pi
    def step_size(self, base_step_size, exponent):
        abs_theta = base_step_size
        return 2*jnp.arctan(jnp.tan(abs_theta/2) * (2.0 ** exponent))

