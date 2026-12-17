from typing import NamedTuple

import jax
from jax.typing import ArrayLike
from jax import numpy as jnp

from automcmc.preconditioning import (
    Preconditioner,
    is_dense,
    adapt_base_precond_state
)

class Counters(NamedTuple):
    """
    A :class:`NamedTuple` used for relevant counters.
    """

    n_samples: ArrayLike = jnp.array(0)
    """Total number of sample steps."""

    round_step: ArrayLike = jnp.array(0)
    """Number of steps within the round."""


class RoundStats(NamedTuple):
    """
    A :class:`NamedTuple` used for round-based adaptation. Its contents
    are cleared at the end of each round.
    """

    mean_step_size: ArrayLike | None = None
    """Online mean step size for the round."""

    mean_acc_prob: ArrayLike | None = None
    """Online mean acceptance probability for the round."""

    rev_rate: ArrayLike | None = None
    """Online reversibility rate for the round."""

    sample_mean: ArrayLike | None = None
    """Online mean of the flattened sample field."""

    sample_var: ArrayLike | None = None
    """Online variance estimate of the flattened sample field."""


def make_round_stats(
        prototype_x_flat: ArrayLike,
        sample_var_shape: tuple[int, ...] | None = None,
        preconditioner: Preconditioner | None = None
    ) -> RoundStats:
    """
    Factory for :class:`RoundStats` that uses hints to get the right dtypes
    and shapes.
    """
    if sample_var_shape is None:
        assert preconditioner is not None
        sample_var_shape = (
            2*prototype_x_flat.shape
            if is_dense(preconditioner)
            else prototype_x_flat.shape
        )
    return RoundStats(
        mean_step_size = jnp.zeros_like(prototype_x_flat, shape=()),
        mean_acc_prob = jnp.zeros_like(prototype_x_flat, shape=()),
        rev_rate = jnp.zeros_like(prototype_x_flat, shape=()),
        sample_mean = jnp.zeros_like(prototype_x_flat),
        sample_var = jnp.zeros_like(prototype_x_flat, shape=sample_var_shape)
    )


def empty_round_stats(round_stats):
    return make_round_stats(
        round_stats.sample_mean,
        sample_var_shape=jnp.shape(round_stats.sample_var)
    )


def update_online_mean(prev_mean, new_x, np1):
    return prev_mean + (new_x - prev_mean) / np1


def self_prod(sample_var, y):
    return y * y if jnp.ndim(sample_var) == 1 else jnp.outer(y, y)


# update statistics
# use the "tracking-error" formula for updating means, based on the identity
#     m_n+1 = (n*m_n + x_{n+1}) / (n+1) = ((n+1)*m_n + (x_{n+1}-m_n)) / (n+1)
#           = m_n + (x_{n+1}-m_n)/(n+1)
# use Welford's_online_algorithm to update covariance matrices
# https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm
#     v_n+1 = [n*v_n + (x_n+1 - m_n+1)(x_n+1 - m_n)^T]/(n+1)
#
# Note that we can avoid keeping track of the pre-update mean, and thus save
# memory. From the mean update formula,
#   (n+1)*m_n+1 = n*m_n + x_{n+1}
# => m_n = ((n+1)*m_n+1 - x_{n+1})/n
# for all n>0. Hence
#   x_n+1 - m_n = x_n+1 - ((n+1)*m_n+1 - x_{n+1})/n
#   = x_n+1 - ((n+1)/n)*m_n+1 + x_{n+1}/n
#   = ((n+1)/n)x_n+1 - ((n+1)/n)*m_n+1
#   = ((n+1)/n)(x_n+1 - m_n+1)
# And therefore for all n>0
#   v_n+1 = [n*v_n + (x_n+1 - m_n+1)(x_n+1 - m_n)^T]/(n+1)
#   = [n*v_n + ((n+1)/n)(x_n+1 - m_n+1)(x_n+1 - m_n+1)^T]/(n+1)
#   = (n/(n+1))*v_n + (x_n+1 - m_n+1)(x_n+1 - m_n+1)^T / n
# which doesn't depend on m_n. For n=0, use that m_0=v_0=0 and so m_1=x_1.
# Hence,
#   v_1 = [0*0 + 0*(x_n+1 - 0)^T] / 1 = 0 = v_0
def record_post_sample_stats(
        counters: Counters,
        round_stats: RoundStats,
        avg_fwd_bwd_step_size: ArrayLike,
        acc_prob: ArrayLike,
        rev_pass: ArrayLike,
        x_flat: ArrayLike
    ) -> tuple[Counters, RoundStats]:
    """
    Update counters and round statistics after a sample step.
    """

    # safe unpack
    round_step = counters.round_step
    mean_step_size = round_stats.mean_step_size
    mean_acc_prob = round_stats.mean_acc_prob
    rev_rate = round_stats.rev_rate
    sample_mean = round_stats.sample_mean
    sample_var = round_stats.sample_var

    # update counters
    new_round_step = round_step + 1
    counters = Counters(
        n_samples = counters.n_samples + 1,
        round_step = new_round_step
    )

    # update online means
    mean_step_size = update_online_mean(
        mean_step_size, avg_fwd_bwd_step_size, new_round_step
    )
    mean_acc_prob = update_online_mean(
        mean_acc_prob, acc_prob, new_round_step
    )
    rev_rate = update_online_mean(
        rev_rate, rev_pass, new_round_step
    )
    sample_mean = update_online_mean(
        sample_mean, x_flat, new_round_step
    )

    # update online var
    cent_x_self_prod = self_prod(sample_var, x_flat - sample_mean)
    sample_var = jax.lax.cond(
        # note: fields in `Counters` are guaranteed to be singletons
        # under vectorized sampling, so this `lax.cond` (lazy eval) is NOT
        # replaced by a `lax.select` (eager eval) in that setting
        round_step == 0,
        lambda v, p: v,
        lambda v, p: (round_step/new_round_step)*v + p/round_step,
        sample_var,
        cent_x_self_prod
    )

    return counters, RoundStats(
        mean_step_size = mean_step_size,
        mean_acc_prob = mean_acc_prob,
        rev_rate = rev_rate,
        sample_mean = sample_mean,
        sample_var = sample_var
    )

# Update sampler parameters using the adaptation statitics of a round
# See `adapt` method in AutoStep
def update_sampler_params_after_round(
        step_size_selector,
        base_step_size,
        base_precond_state,
        round_stats,
        counters
        ):
    n_samples_in_round = counters.round_step

    # set the average step size of the prev round as the new base step size
    # use the same smoothing as for the preconditioner
    new_base_step_size = step_size_selector.adapt_base_step_size(
        base_step_size, round_stats.mean_step_size, n_samples_in_round
    )

    # adapt the preconditioner
    new_base_precond_state = adapt_base_precond_state(
        base_precond_state, round_stats, n_samples_in_round
    )

    # # debug
    # jax.debug.print(
    #     "End of round {}\nbase_precond_state={}\nround_stats={}\nnew_base_precond_state={}",
    #     current_round(n_samples_in_round),
    #     base_precond_state,
    #     round_stats,
    #     new_base_precond_state
    # )

    # reset round step counter, empty the adapt recorder, and return
    return (
        new_base_step_size,
        new_base_precond_state,
        empty_round_stats(round_stats),
        counters._replace(round_step = jnp.zeros_like(counters.round_step))
    )
