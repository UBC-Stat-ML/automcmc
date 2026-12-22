from abc import ABCMeta, abstractmethod
from typing import Optional

import jax
from jax import numpy as jnp
from jax.typing import ArrayLike

import chex

from automcmc import selectors, statistics, utils
from automcmc.automcmc import AutoMCMC, AutoMCMCState

@chex.dataclass(frozen=True)
class AutoStepState(AutoMCMCState):
    """
    Extends :class:`AutoMCMCState` to keep track of the selector parameters.
    """

    selector_params: tuple[ArrayLike, ArrayLike] | None = None
    """Possibly random step size selector parameters."""


class AutoStep(AutoMCMC, metaclass=ABCMeta):
    """
    Defines the interface for AutoStep MCMC kernels as described in
    Liu et al. (2025).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._auto_step_size_fn = self.selector.gen_executor(self)
        self.state_class = AutoStepState


    def refresh_aux_vars(self, state: AutoStepState) -> AutoStepState:
        # use parent method to possibly randomize the preconditioner
        state = super().refresh_aux_vars(state)

        # draw selector parameters
        rng_key, selector_key = jax.random.split(state.rng_key)
        return state.replace(
            rng_key = rng_key,
            selector_params = self.selector.draw_parameters(selector_key)
        )


    def step_size(self, base_step_size, exponent):
        """
        Compute the step size associated with an exponent. Default implementation
        gives a base-2 exponential lattice.

        :param base_step_size: The within-round-fixed step size.
        :param exponent: Integer enumerating the lattice of step sizes.
        :return: Step size.
        """
        return base_step_size * (2.0 ** exponent)


    @abstractmethod
    def involution(self, step_size, state):
        """
        Apply the involution.

        .. important:: Implementations may assume that the `state` argument has
            all fresh buffers. Likewise, implementations must enforce that all
            buffers are fresh after a call to this function.

        :param step_size: Step size to use in the involutive transformation.
        :param state: Current state.
        :return: Updated state.
        """
        pass


    # all but the constrained sampler use involutions that are guaranteed to
    # succeed, so we don't need to build the roundtrip state to check if it
    # matches the initial state
    def maybe_get_roundtrip_state(self, step_size, next_state):
        return None


    def auto_step_size(self, state):
        """
        Find an appropriate step size using the criterion defined by the
        `selector`.

        :param state: Current state.
        :return: A step size.
        """
        return self._auto_step_size_fn(state)


    def reversibility_check(
            self,
            initial_state: AutoMCMCState,
            proposed_state: AutoMCMCState,
            roundtrip_state: Optional[AutoMCMCState]
        ) -> bool:
        """
        Reversibility check for the underlying involution. By default it is
        assumed that this is always true, but some samplers may override this
        to implement pseudo-involutions that require this check.

        :param initial_state: Initial sampler state.
        :param proposed_state: Proposed state.
        :param roundtrip_state: Roundtrip state.
        :return bool: True if reversibility check passed.
        """
        return True


    def next_state_accepted(self, init_state, proposed_state):
        return proposed_state


    def next_state_rejected(self, init_state, proposed_state):
        # keep everything from init_state except for stats
        # note: counters are handled in `sample_single_chain`
        return init_state.replace(round_stats = proposed_state.round_stats)


    def sample_single_chain(
            self,
            state: AutoMCMCState,
            model_args: tuple,
            model_kwargs: dict
        ) -> AutoMCMCState:
        """
        Implements a single step of Algorithm 1 in Biron-Lattes et al. (2024).

        :param state: Current state.
        :param model_args: Arguments provided to the model.
        :param model_kwargs: Keyword arguments provided to the model.
        :return: The updated state.
        """
        # generate accept key and store the updated master key in the state
        rng_key, accept_key = jax.random.split(state.rng_key)
        state = state.replace(rng_key = rng_key)

        # refresh auxiliary variables, update the log joint
        # density, and finally check if the latter is finite. Since the
        # position is unchanged after aux var refresh, we may skip recomputing
        # the tempered potential by using the specialized update method
        state = self.update_kinetic_energy(
            self.refresh_aux_vars(state)
        )

        # forward step size search
        if selectors.DEBUG_EXECUTOR:
            jax.debug.print("\nautostep forward:", ordered=True)
        state, fwd_exponent = self.auto_step_size(state)
        fwd_step_size = self.step_size(state.base_step_size, fwd_exponent)

        # apply full involution with fwd step and recompute log joint
        # TODO: this state was already seen in the loop above, can we cache
        # it without incurring too much memory increase? Need to deal with
        # the exponent <- exponent-1 adjustment with grow vs shrink
        proposed_state = self.involution(fwd_step_size, state)

        # backward step size search
        if selectors.DEBUG_EXECUTOR:
            jax.debug.print("autostep backward:", ordered=True)
        proposed_state, bwd_exponent = self.auto_step_size(proposed_state)
        bwd_step_size = self.step_size(state.base_step_size, bwd_exponent)
        avg_fwd_bwd_step_size = 0.5 * (fwd_step_size + bwd_step_size)

        # check autostep reversibility (failure of the underlying involution is
        # handled inside `auto_step_size`)
        reversibility_passed = fwd_exponent == bwd_exponent

        # sanitize possible nan in proposed log joint, setting them to -inf
        # this may happen for some too large initial step sizes, which
        # `shrink_step_size` may fail to fix before hitting max num of iters
        # can also happen when fwd involution outright fails, as in the case of
        # constrained samplers
        proposed_log_joint = jnp.where(
            jnp.isnan(proposed_state.log_joint),
            -jnp.inf,
            proposed_state.log_joint
        )

        # Metropolis-Hastings step
        # note: when the magnitude of log_joint is ~ 1e8, the difference in
        # Float32 precision of two floats next to each other can be >> 1.
        # For this reason, we consider 2 consecutive floats to be equal.
        log_joint_diff = utils.numerically_safe_diff(
            state.log_joint, proposed_log_joint
        )
        acc_prob = jnp.clip(
            reversibility_passed * jnp.exp(log_joint_diff), None, 1.
        )
        if selectors.DEBUG_EXECUTOR:
            jax.debug.print(
                "reversible? {}, acc_prob={:.2f}, avg_fwd_bwd_step_size={:.2e}",
                reversibility_passed,
                acc_prob,
                avg_fwd_bwd_step_size,
                ordered=True
            )

        # build the next state depending on the MH outcome
        next_state = jax.lax.cond(
            jax.random.bernoulli(accept_key, acc_prob),
            self.next_state_accepted,
            self.next_state_rejected,
            state,
            proposed_state
        )

        # Handle forced broadcasting of the counters field that occurs due to
        # cond running under vmap (this is harmless when no vmap is involved).
        next_state = next_state.replace(counters = proposed_state.counters)

        # collect statistics
        # need to set `is_warmup` before the counters are updated
        is_adapt_round = self.is_adapt_round(
            utils.current_round(next_state.counters.n_samples)
        )
        new_counters, new_stats = statistics.record_post_sample_stats(
            next_state.counters,
            next_state.round_stats,
            avg_fwd_bwd_step_size,
            acc_prob,
            reversibility_passed,
            jax.flatten_util.ravel_pytree(
                getattr(next_state, self.sample_field)
            )[0]
        )
        next_state = next_state.replace(
            counters = new_counters, round_stats = new_stats
        )

        # do any end-of-step adaptation required by the selector
        next_state = self.selector.adapt_after_step(
            next_state, acc_prob, is_adapt_round
        )

        # maybe do end-of-round adaptation
        next_state = self.maybe_adapt_after_round(next_state)

        return next_state

