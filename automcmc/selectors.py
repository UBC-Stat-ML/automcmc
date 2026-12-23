from abc import ABC, ABCMeta, abstractmethod

import jax
from jax import numpy as jnp
from jax.typing import ArrayLike

import numpyro

from automcmc import utils, statistics

DEBUG_EXECUTOR = False


class StepSizeSelector(ABC):
    """
    Abstract class for defining criteria for automatically selecting step sizes
    at each Markov step.
    """

    step_size_stats_cls: type = statistics.StepSizeStats
    """
    Type of step size statistics container. By default uses
    :class:`statistics.StepSizeStats`.
    """

    def __init__(self, *args, **kwargs):
        pass


    def draw_parameters(self, rng_key):
        """
        Draw the random parameters used (if any) by the selector. By default
        this returns `None`.

        :param rng_key: Random number generator key.
        :return: Random instance of the parameters used by the selector.
        """
        return None


    def adapt_after_step(self, state, acc_prob, is_adapt_round):
        """
        An entry point to allow for per-step adaptation. Only non-trivially
        implemented in :class:`DualAveragingSelector`.
        """
        return state


    def adapt_base_step_size_after_round(
            self,
            base_step_size: ArrayLike,
            step_size_stats: statistics.StepSizeStats,
        ) -> jax.Array:
        """
        Criterion for adapting the base step size after a round of sampling. By
        default it returns the average step size used in the round. Specific
        selectors can override this behavior.

        :param base_step_size: Previous base step size.
        :param mean_step_size: Average step size used in the round.
        :return: An updated base step size.
        """
        return step_size_stats.mean_step_size


    @abstractmethod
    def gen_executor(self, kernel):
        """
        Factory for the procedure implementing the logic of a selector.

        :param kernel: An instance of :class:`autostep.AutoStep`.
        :return: A function.
        """
        pass



def dummy_executor(state):
    """No-op executor"""
    return state, 0


class FixedStepSizeSelector(StepSizeSelector):
    """
    A dummy selector that never adjusts the step size.
    """

    def adapt_base_step_size_after_round(
            self,
            base_step_size: ArrayLike,
            step_size_stats: statistics.StepSizeStats,
        ) -> jax.Array:
        return base_step_size


    def gen_executor(self, kernel):
        return dummy_executor


#######################################
# Dual averaging step size adaptation
# TODO: we could implement a version of "find_reasonable_step_size" simply
# by calling here an acceptance prob bracketing scheme, and returning that
# as the calibrated base_step_size
#######################################

class DualAveragingSelector(StepSizeSelector):
    """
    Adapts the step size using the dual averaging algorithm with the default
    parameters used by Stan.
    """

    step_size_stats_cls: type = statistics.DualAveragingStats

    def __init__(
            self,
            *args,
            t0 = 10,
            kappa = 0.75,
            gamma = 0.05,
            target_ap = None,
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self.t0 = t0
        self.kappa = kappa
        self.gamma = gamma
        self.target_ap = target_ap


    def do_adapt_after_step(self, state, acc_prob):
        # unpack
        # note that t>=1 because counters are updated before calling this
        t = state.counters.round_step
        step_size_stats = state.round_stats.step_size_stats
        g_avg = step_size_stats.mean_sub_gradient
        x_avg = step_size_stats.mean_log_step_size
        long_run_val = step_size_stats.long_run_val

        # If this is the first step of a new round, the base_step_size was just
        # set at the end of the prev step (last step of prev round) to be equal
        # to the average step size of the previous round. We use this as the
        # long_run_val for the (log-)step size for the rest of this new round.
        long_run_val = jnp.where(
            t == 1, jnp.log(state.base_step_size), long_run_val
        )

        # update running average of sub-gradient
        g = self.target_ap - acc_prob
        weight_g = jnp.reciprocal(t + self.t0)
        g_avg = g_avg*(1 - weight_g) + g*weight_g

        # update running average of log step size
        # intuition: absent a signal (g_avg=0), the log step size should be set
        # to its long_run_val. The signal corrects the bias of long_run_val wrt
        # the targeted average acceptance probability
        x_t = long_run_val - g_avg*(jnp.sqrt(t) / self.gamma)
        weight_t = t ** (-self.kappa)
        x_avg = (1 - weight_t) * x_avg + weight_t * x_t

        # return state with updated base_step_size and step size statistics
        return state.replace(
            base_step_size = jnp.exp(x_avg),
            round_stats = state.round_stats._replace(
                step_size_stats = step_size_stats.replace(
                    mean_log_step_size = x_avg,
                    mean_sub_gradient = g_avg,
                    long_run_val = long_run_val
                )
            )
        )


    def adapt_after_step(self, state, acc_prob, is_adapt_round):
        """
        Do one iteration of dual averaging adaptation if we are still in the
        warmup phase.

        .. note: `state` has already gone through `record_post_sample_stats`.
            In particular, the counters have been updated.

        :param state: the current state.
        :param acc_prob: the acceptance probability of the step.
        :param is_adapt_round: is this still an adaptation round?
        :return: updated state if still adapting.
        """
        return jax.lax.cond(
            is_adapt_round,
            self.do_adapt_after_step,
            numpyro.util.identity,
            state,
            acc_prob
        )


    def gen_executor(self, kernel):
        # avoid circular import
        from automcmc import autohmc

        # NB: keep updated!
        if isinstance(kernel, autohmc.AutoHMC):
            self.target_ap = 0.651
        else:
            self.target_ap = 0.234

        return dummy_executor



#######################################
# acceptance probability bracketing
#######################################

class AcceptProbBracketingSelector(StepSizeSelector, metaclass=ABCMeta):
    """
    Class of selectors that adjust the step size by bracketing the acceptance
    probability in a possibly randomized interval (Biron-Lattes et al. 2024,
    Liu et al. 2025)

    :param max_n_iter: Maximum number of step size doubling/halvings.
    :param bounds_sampler: A function that takes a PRNG key and samples a pair
        of endpoints used in the step-size selection loop. Defaults to ordered
        log-uniform random variables.
    """

    def __init__(
            self,
            *args,
            max_n_iter=14, # 2**14~1.6e4 => step size changes +/- 4 orders of mag
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self.max_n_iter = max_n_iter


    def draw_parameters(self, rng_key):
        """
        Draw the random parameters used (if any) by the selector.

        :param rng_key: Random number generator key.
        :return: Random instance of the parameters used by the selector.
        """
        return jax.lax.sort(jax.random.exponential(rng_key, (2,)) * (-1))


    @staticmethod
    @abstractmethod
    def should_grow(parameters, log_diff):
        """
        Decide if step size should grow based on `parameters` and current log joint
        difference `log_diff`.

        :param parameters: selector parameters.
        :param log_diff: log joint difference.
        :return: `True` if step size should grow; `False` otherwise.
        """
        pass


    @staticmethod
    @abstractmethod
    def should_shrink(parameters, log_diff):
        """
        Decide if step size should shrink based on `parameters` and current log joint
        difference `log_diff`.

        :param parameters: selector parameters.
        :param log_diff: log joint difference.
        :return: `True` if step size should shrink; `False` otherwise.
        """
        pass


    def direction(self, parameters, log_diff):
        """
        Compute direction of movement for the step size exponent.

        :param parameters: selector parameters.
        :param log_diff: log joint difference.
        :return: `+1` for growing, `-1` for shrinking, and `0` otherwise.
        """
        return (
            1*self.should_grow(parameters, log_diff) -
            1*self.should_shrink(parameters, log_diff)
        )


    def gen_executor(self, kernel):
        """
        Generates a function that implements the logic for automatically
        selecting a step size by bracketing the acceptance probability, as
        described in Algorithm 2 of Biron-Lattes et al. (2024) and
        Liu et al. (2025).

        :param kernel: An instance of :class:`autostep.AutoStep`.
        :return: A function.
        """
        assert self is kernel.selector # sanity check

        def loop_body(carry):
            (
                # this doesnt change inside the loop
                state,
                # these do change
                exponent,
                direction,
                _, # keep_going
            ) = carry

            # update exponent and step size
            # note: in the first iteration exponent=direction=0, so this yields
            # the base step size
            exponent += direction
            step_size = kernel.step_size(state.base_step_size, exponent)

            # involution (implies update log joint)
            next_state = kernel.involution(step_size, state)

            # roundtrip involution (no need to update log joint)
            # this is a no-op if sampler uses an involution that is guaranteed
            # to succeed
            roundtrip_state = kernel.maybe_get_roundtrip_state(
                step_size, next_state
            )

            # check reversibility of the underlying involution
            # if it failed, set next log joint diff to -inf
            reversibility_passed = kernel.reversibility_check(
                state,
                next_state,
                roundtrip_state
            )
            next_log_joint_diff = jnp.where(
                reversibility_passed,
                # `numerically_safe_diff` is used to avoid corner cases where
                # the step size is 0 already but, because of floating point
                # arithmetic, the log joint at this fictituous "next" point is
                # exactly equal to the next float of `init_log_joint`
                utils.numerically_safe_diff(
                    state.log_joint, next_state.log_joint
                ),
                -jnp.inf
            )

            # compute new direction of movement for the exponent
            # set actual direction only in first pass
            selector_params = state.selector_params
            new_direction = self.direction(selector_params, next_log_joint_diff)
            direction = jnp.where(exponent==0, new_direction, direction)

            # check termination
            keep_going = jnp.logical_and(
                # still within budget of iterations
                jnp.abs(exponent) < self.max_n_iter,
                jnp.logical_and(
                    # we decided to change the exponent in the first iteration
                    jnp.logical_or(exponent > 0, jnp.abs(direction) > 0),
                    # we can only keep going in the original direction
                    jnp.logical_or(exponent == 0, new_direction == direction)
                )
            )

            # maybe print debug info
            if DEBUG_EXECUTOR:
                jax.debug.print(
                    "dir: {d: d}: base: {bs:.2e} + exp: {e:>2} = ss: {s:.2e} "
                    "| (L0, L1, DL, NDL): ({l0: .2e},{l1: .2e},{dl: .2e},"
                    "{ndl: .2e}) | bounds: ({a: .2e},{b: .2e})",
                    ordered=True,
                    d=direction,
                    bs=state.base_step_size,
                    e=exponent,
                    s=step_size,
                    l0=state.log_joint,
                    l1=next_state.log_joint,
                    dl=next_state.log_joint-state.log_joint,
                    ndl=next_log_joint_diff,
                    a=selector_params[0],
                    b=selector_params[1]
                )

            # return updated carry
            return (
                state,
                exponent,
                direction,
                keep_going
            )

        # TODO: can we spit out `next_state` too so that we don't have to
        # recompute it in a way that doesn't involve too much memory? We would
        # need to handle the fact that growing requires backtracking, but not
        # shrinking.
        # Note: right now, `state` is never updated because we don't have stats
        # that change during the loop. If we reactivate the counter for target
        # evaluations, this needs to change
        def auto_step_size_fn(state):
            # run the loop, with first iteration corresponding to exponent=0
            # (i.e., base step size), where the direction of improvement is
            # decided (+1,-1).
            new_state, exponent, direction, keep_going = jax.lax.while_loop(
                lambda carry: carry[-1], # itemgetter(-1) does not work (`TypeError: cannot create weak reference to 'operator.itemgetter' object`),
                loop_body,
                (state, 0, 0, True)
            )

            # deduct 1 step to avoid cliffs when increasing exponent, but only
            # if we didn't go over the max number of iterations (so that no
            # cliff was actually seen)
            # Note: this adjustment is necessary not only for the correctness
            # of AsymmetricSelectors, but also because more complicated
            # involutions (HMC with many steps, constrained mcmc) actually face
            # cliffs (think divergences with HMC)
            exponent = jnp.where(
                jnp.logical_and(exponent > 0, exponent < self.max_n_iter),
                exponent-1,
                exponent
            )

            return state, exponent

        return auto_step_size_fn



class AsymmetricSelector(AcceptProbBracketingSelector):
    """
    Asymmetric selector.
    """

    @staticmethod
    def should_grow(bounds, log_diff):
        return log_diff > bounds[1]

    @staticmethod
    def should_shrink(bounds, log_diff):
        return jnp.logical_or(
            jnp.logical_not(jnp.isfinite(log_diff)),
            log_diff < bounds[0]
        )



class DeterministicSelector(AcceptProbBracketingSelector):
    """
    Asymmetric selector with fixed deterministic endpoints
    """

    def __init__(
        self,
        *args,
        p_lo=0.0001,
        p_hi=0.9999,
        **kwargs
        ):
        """
        :param p_lo: Left endpoint in [0,1].
        :param p_hi: Right endpoint in [0,1].
        :param *args: Additional arguments for
            class:`AcceptProbBracketingSelector`.
        :param **kwargs: Additional keyword arguments for
            class:`AcceptProbBracketingSelector`.
        """
        super().__init__(*args, **kwargs)
        assert p_lo < p_hi and 0 < p_lo and p_hi <= 1
        self.fixed_bounds = jnp.log(jnp.array([p_lo, p_hi]))


    def draw_parameters(self, rng_key):
        return self.fixed_bounds



class SymmetricSelector(AcceptProbBracketingSelector):
    """
    Symmetric selector.
    """

    @staticmethod
    def should_grow(bounds, log_diff):
        return jnp.abs(log_diff) + bounds[1] < 0

    @staticmethod
    def should_shrink(bounds, log_diff):
        return jnp.logical_or(
            jnp.logical_not(jnp.isfinite(log_diff)),
            jnp.abs(log_diff) + bounds[0] > 0
        )



class DeterministicAsymmetricSelector(
    DeterministicSelector,
    AsymmetricSelector
    ):
    """Deterministic asymmetric selector"""



class DeterministicSymmetricSelector(
    DeterministicSelector,
    SymmetricSelector
    ):
    """Deterministic symmetric selector"""


#######################################
# maximum expected jump distance
#######################################

class MaxEJDSelector(StepSizeSelector):

    # TODO: try to simplify this code
    def gen_executor(self, kernel):

        def expected_jump_dist(eps, state):
            # take the step (no need to update log joint since involutions must
            # do that)
            next_state = kernel.involution(eps, state)

            # compute the Mahalanobis distance using the given preconditioner
            x_flat = jax.flatten_util.ravel_pytree(state.x)[0]
            next_x_flat = jax.flatten_util.ravel_pytree(next_state.x)[0]
            dx = next_x_flat - x_flat
            U = state.precond_state.inv_var_triu_factor
            dx_std = U.T @ dx if jnp.ndim(U) == 2 else U * dx
            dist = jnp.linalg.norm(dx_std)

            # compute min(fwd,bwd) acc prob and return the worst-case EJD
            log_joint_diff = next_state.log_joint-state.log_joint
            min_acc_prob = jnp.exp(-jnp.abs(log_joint_diff))
            return state, min_acc_prob*dist

        def gen_optim_ejd_funcs(kernel, direction):
            assert direction == 1 or direction == -1
            def cond_fn(carry):
                e, old_ejd, new_ejd, *_ = carry
                return jnp.logical_and(jnp.sign(e) == direction, new_ejd>old_ejd)

            def body_fn(carry):
                e, _, new_ejd, state = carry
                e = e + direction
                old_ejd = new_ejd
                eps = kernel.step_size(state.base_step_size, e)
                state, new_ejd = expected_jump_dist(eps, state)
                if DEBUG_EXECUTOR:
                    jax.debug.print(
                        "e={}, old_ejd={}, new_ejd={}", e, old_ejd, new_ejd, ordered=True
                    )
                return (e, old_ejd, new_ejd, state)

            return cond_fn, body_fn

        inc_cond_fn, inc_body_fn = gen_optim_ejd_funcs(kernel, 1)
        dec_cond_fn, dec_body_fn = gen_optim_ejd_funcs(kernel, -1)

        def auto_step_size_fn(state):
            # check EJD for staying put, doubling, and halving
            base_eps = kernel.step_size(state.base_step_size, 0)
            state, base_eps_ejd = expected_jump_dist(base_eps, state)
            inc_eps = kernel.step_size(state.base_step_size, 1)
            state, inc_eps_ejd = expected_jump_dist(inc_eps, state)
            dec_eps = kernel.step_size(state.base_step_size, -1)
            state, dec_eps_ejd = expected_jump_dist(dec_eps, state)

            # check which direction gives the best improvement
            # Note: KEY IMPLEMENTATION DETAIL
            # argmax defaults to first elem when they are all equal. In particular,
            # when all(all_ejd==0), the decrease direction is selected. This is
            # intentional! Doing this allows the algorithm to decrease the step
            # size since it is clearly too agressive.
            all_ejd = jnp.array([dec_eps_ejd,base_eps_ejd,inc_eps_ejd])
            imax = all_ejd.argmax()
            new_ejd = all_ejd[imax]
            exponent = jnp.array([-1,0,1])[imax]
            if DEBUG_EXECUTOR:
                jax.debug.print(
                    "init: base_eps_ejd={}, inc_eps_ejd={}, dec_eps_ejd={}"
                    " -> e={}", base_eps_ejd, inc_eps_ejd, dec_eps_ejd, exponent,
                    ordered=True
                )

            # maybe greedily increase if doubling gave the highest EJD
            # at the end, undo last doubling that caused a marginal decrease in EJD
            exponent, _, new_ejd, state = jax.lax.while_loop(
                inc_cond_fn,
                inc_body_fn,
                (exponent, -1, new_ejd, state)
            )
            exponent = jnp.where(exponent>0,exponent-1,exponent) # old_ejd < 0 so we always enter the loop if exponent>0

            # maybe greedily decrease if halving gave the highest EJD
            # at the end, undo last halving that caused a marginal decrease in EJD
            exponent, _, new_ejd, state = jax.lax.while_loop(
                dec_cond_fn,
                dec_body_fn,
                (exponent, -1, new_ejd, state) # old_ejd < 0 so we always enter the loop if exponent<0
            )
            exponent = jnp.where(exponent<0,exponent+1,exponent)

            if DEBUG_EXECUTOR:
                jax.debug.print("final: e={}", exponent, ordered=True)

            return state, exponent

        return auto_step_size_fn
