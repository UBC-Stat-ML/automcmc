from typing import NamedTuple

import jax
from jax.typing import ArrayLike
from jax import numpy as jnp

import chex

from automcmc.preconditioning import (
    Preconditioner,
    is_dense,
)

def update_online_mean(prev_mean, new_x, np1):
    return prev_mean + (new_x - prev_mean) / np1


def self_prod(sample_var, y):
    return y * y if jnp.ndim(sample_var) == 1 else jnp.outer(y, y)


class Counters(NamedTuple):
    """
    A :class:`NamedTuple` used for relevant counters.
    """

    n_samples: ArrayLike = jnp.array(0)
    """Total number of sample steps."""

    round_step: ArrayLike = jnp.array(0)
    """Number of steps within the round."""


@chex.dataclass(frozen=True)
class StepSizeStats:
    """
    A :class:`chex.dataclass` used for round-based adaptation of step sizes.
    Its contents are cleared at the end of each round. Selectors can extend
    this class to support additional functionalities.
    """

    mean_step_size: ArrayLike
    """Online mean step size for the round."""

    @classmethod
    def dict_from_prototype(cls, scalar_prototype):
        return dict(mean_step_size = jnp.zeros_like(scalar_prototype))


    @classmethod
    def from_prototype(cls, scalar_prototype):
        return cls(**cls.dict_from_prototype(scalar_prototype))


    def update(self, avg_fwd_bwd_step_size, new_round_step):
        """Update stats after a sampling step."""
        return self.replace(
            mean_step_size = update_online_mean(
                self.mean_step_size, avg_fwd_bwd_step_size, new_round_step
            )
        )



@chex.dataclass(frozen=True)
class DualAveragingStats(StepSizeStats):
    """
    A specialized :class:`StepSizeStats` class used for dual-averaging step
    size adaptation.
    """

    mean_log_step_size: ArrayLike
    """Online mean of the log of the step size for the round."""

    mean_sub_gradient: ArrayLike
    """Online mean of the sub-gradient."""

    long_run_val: ArrayLike
    """
    The value for the log step-size obtained if there was no discrepancy
    between the target and the running average acceptance probability.
    """

    @classmethod
    def dict_from_prototype(cls, scalar_prototype):
        parent_dict = super(DualAveragingStats, cls).dict_from_prototype(
            scalar_prototype
        )
        return dict(
            mean_log_step_size = jnp.zeros_like(scalar_prototype),
            mean_sub_gradient = jnp.zeros_like(scalar_prototype),
            # this is irrelevant since it is overwritten at the first step of
            # the first (or next, depending on where we call this) round
            long_run_val = jnp.zeros_like(scalar_prototype),
            **parent_dict
        )



class RoundStats(NamedTuple):
    """
    A :class:`NamedTuple` used for round-based adaptation. Its contents
    are cleared at the end of each round.
    """

    step_size_stats: StepSizeStats
    """Contains step-size related statistics."""

    mean_acc_prob: ArrayLike
    """Online mean acceptance probability for the round."""

    rev_rate: ArrayLike
    """Online reversibility rate for the round."""

    sample_mean: ArrayLike
    """Online mean of the flattened sample field."""

    sample_var: ArrayLike
    """Online variance estimate of the flattened sample field."""


def make_round_stats(
        step_size_stats_cls: type,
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
    scalar_prototype = jnp.zeros_like(prototype_x_flat, shape=())
    return RoundStats(
        step_size_stats = step_size_stats_cls.from_prototype(scalar_prototype),
        mean_acc_prob = jnp.zeros_like(scalar_prototype),
        rev_rate = jnp.zeros_like(scalar_prototype),
        sample_mean = jnp.zeros_like(prototype_x_flat),
        sample_var = jnp.zeros_like(prototype_x_flat, shape=sample_var_shape)
    )


def empty_round_stats(round_stats):
    return make_round_stats(
        type(round_stats.step_size_stats),
        round_stats.sample_mean,
        sample_var_shape=jnp.shape(round_stats.sample_var)
    )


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
    step_size_stats = round_stats.step_size_stats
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
        step_size_stats = step_size_stats.update(
            avg_fwd_bwd_step_size, new_round_step
        ),
        mean_acc_prob = mean_acc_prob,
        rev_rate = rev_rate,
        sample_mean = sample_mean,
        sample_var = sample_var
    )

