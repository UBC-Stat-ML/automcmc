from abc import ABCMeta, abstractmethod
from functools import partial
from typing import Any

import jax
from jax import flatten_util
from jax import numpy as jnp
from jax import random
from jax.typing import ArrayLike

import chex

import numpyro

from automcmc import initialization
from automcmc import preconditioning
from automcmc import selectors
from automcmc import statistics
from automcmc import tempering
from automcmc import utils

@chex.dataclass(frozen=True)
class AutoMCMCState:
    """
    A :class:`chex.dataclass` defining the state of `automcmc` kernels. The
    fields in this class are common to most of the samplers in :mod:`automcmc`.
    Specific samplers can extend this class to add fields required by their
    implementation.
    """

    x: Any
    """
    The sample field, corresponding to a pytree representing a value in
    unconstrained space.
    """

    p_flat: ArrayLike
    """Flattened momentum/velocity vector."""

    rng_key: jax.Array
    """Random number generator key."""

    counters: statistics.Counters
    """An instance of :class:`statistics.Counters`"""

    round_stats: statistics.RoundStats
    """An instance of :class:`statistics.RoundStats`"""

    base_step_size: ArrayLike
    """
    The initial step size. Fixed within a round but possibly updated at the end
    of it.
    """

    base_precond_state: preconditioning.PreconditionerState
    """
    An instance of :class:`preconditioning.PreconditionerState` that is fixed
    within a round but possibly updated at the end of it.
    """

    precond_state: preconditioning.PreconditionerState | None = None
    """
    An instance of :class:`preconditioning.PreconditionerState` that is may be
    mutated at each sample step.
    """

    log_prior: ArrayLike | None = None
    """
    Log-prior density of :attr:`x`. Includes possible log-abs-det-jac values
    associated with transformations to unconstrained space.
    """

    log_lik: ArrayLike | None = None
    """Log-likelihood of :attr:`x`."""

    kinetic_energy: ArrayLike | None = None
    """Negative log-density of :attr:`p_flat`."""

    inv_temp: ArrayLike | None = None
    """
    Optional inverse temperature parameter to target an annealed version of a
    model's distribution.
    """

    @property
    def tempered_potential(self) -> jax.Array:
        """
        Negative of the sum of the log-prior and the weighted log-likelihood.
        """
        return tempering.tempered_potential_from_logprior_and_loglik(
            self.log_prior, self.log_lik, self.inv_temp
        )


    @property
    def log_joint(self) -> jax.Array:
        """Negative of the sum of the tempered potential and kinetic energy."""
        return -(self.tempered_potential + self.kinetic_energy)



def in_axes_builder(prototype_state: AutoMCMCState) -> AutoMCMCState:
    """
    Construct an `in_axes` argument for :func:`jax.vmap` that maps all fields
    to their 0-th axis, except for counters which is passed as is. We leverage
    the fact that the `in_axes` field can be passed a container tree prefix.

    :param prototype_state: prototype_state (only used to get its class).
    :return: an instance of :class:`AutoMCMCState` representing a tree prefix.
    """
    return type(prototype_state)(
        **{k: (0 if k != "counters" else None) for k in prototype_state.keys()}
    )

class AutoMCMC(numpyro.infer.mcmc.MCMCKernel, metaclass=ABCMeta):
    """
    Interface for MCMC samplers that can be understood as automatically
    tuning their key parameters at each step. Any other hyperparameter is
    assumed to be tunable via round-based adaptation.

    Additionally, we build native support for tempered (or annealed) sampling
    of target densities by including the (inverse) temperature parameter into
    the state of the sampler. This permits adjusting the parameter as the
    sampling progresses, enabling further implementation of tempering-based
    ensemble MCMC algorithms.
    """

    # surprisingly, you *can* have an __init__ method in an ABC class; see
    # https://stackoverflow.com/q/72924810/5443023
    def __init__(
        self,
        model=None,
        potential_fn=None,
        logprior_and_loglik = None,
        init_base_step_size = 1.0,
        # we need this for all AutoMCMC methods only for step size adapt rule
        selector = selectors.SymmetricSelector(),
        preconditioner = preconditioning.FixedDiagonalPreconditioner(),
        init_inv_temp = None,
        optimize_init_params = False,
    ):
        self._model = model
        self._potential_fn = potential_fn
        self.logprior_and_loglik = logprior_and_loglik
        self._postprocess_fn = None
        self._step_fn = self.sample_single_chain
        self.init_base_step_size = init_base_step_size
        self.selector = selector
        self.preconditioner = preconditioner
        self.init_inv_temp = (
            None if init_inv_temp is None else jnp.array(init_inv_temp)
        )
        self.optimize_init_params = optimize_init_params
        self.state_class = AutoMCMCState


    def init_single_state_skeleton(
            self,
            initial_params: Any,
            rng_key: jax.Array
        ) -> AutoMCMCState:
        x_flat = flatten_util.ravel_pytree(initial_params)[0]
        return self.state_class(
            x = initial_params,
            p_flat = jnp.zeros_like(x_flat),
            rng_key = rng_key,
            counters = statistics.Counters(),
            round_stats = statistics.make_round_stats(
                self.selector.step_size_stats_cls,
                x_flat,
                preconditioner = self.preconditioner
            ),
            base_step_size = jnp.array(self.init_base_step_size),
            base_precond_state = preconditioning.init_base_precond_state(
                x_flat, self.preconditioner
            ),
            inv_temp = (
                None if self.init_inv_temp is None
                else jnp.array(self.init_inv_temp)
            ),
        )


    def init_extras(self, state: AutoMCMCState) -> AutoMCMCState:
        """
        Subclasses can overload this method to carry out additional
        initializations. Note that the implementation must explicitly handle
        the possibility of running in vectorized mode.
        """
        return state


    def init_state(
            self,
            initial_params: Any,
            rng_key: jax.Array
        ) -> AutoMCMCState:
        """
        Initialize the state of the sampler. See :meth:`init_extras` for a way
        to customize the initialization to fit a specific sampler's
        requirements.

        :param initial_params: Initial values for the latent parameters.
        :param rng_key: The PRNG key that the sampler should use for simulation.
        :return: The initial state of the sampler.
        """
        # check if we are running in vectorized mode
        is_vectorized = jnp.shape(rng_key) != ()

        # build the skeleton
        if is_vectorized:
            initial_state = jax.vmap(self.init_single_state_skeleton)(
                initial_params, rng_key
            )

            # The above makes a broadcasted Counters object, which is useless
            # since all chains move in lockstep. We undo this here
            initial_state = initial_state.replace(
                counters = statistics.Counters()
            )

            # adjust the sampling function in case of vectorization
            in_axes_state = in_axes_builder(initial_state)
            self._step_fn = jax.vmap(
                self._step_fn,
                # handle model_args, kwargs, and do_adapt_after_step flag
                in_axes = (in_axes_state, None, None, None),
                # this forces the output Counters to have the required
                # singleton structure; see
                # https://github.com/jax-ml/jax/issues/1368#issuecomment-2090435493
                out_axes = in_axes_state
            )
        else:
            initial_state = self.init_single_state_skeleton(
                initial_params, rng_key
            )

        # carry out any other initialization required by the kernel
        initial_state = self.init_extras(initial_state)

        # refresh auxiliary variables and compute all the log density stuff
        fn = lambda s: self.update_log_densities(self.refresh_aux_vars(s))
        if is_vectorized:
            initial_state = jax.vmap(
                fn, in_axes = (in_axes_state,), out_axes = in_axes_state
            )(initial_state)
        else:
            initial_state = fn(initial_state)

        return initial_state


    # Note: this is called by the enclosing numpyro.infer.MCMC object, from the
    # `_single_chain_mcmc` method. When running vectorized, the only thing that
    # NumPyro does for us is make `rng_key` an array of PRNG keys. It is up to
    # us to
    #   1) detect this and
    #   2) handle the required vectorization (i.e., do the vmapping).
    # The same goes for the `sample` method (i.e., the stepping function),
    # which is why here we take care of switching to a vmapped version if
    # vectorization is detected
    def init(
            self,
            rng_key: jax.Array,
            num_warmup: int,
            initial_params: Any,
            model_args: tuple,
            model_kwargs: dict
        ) -> AutoMCMCState:

        # determine number of adaptation rounds
        self.adapt_rounds = utils.n_warmup_to_adapt_rounds(
            jnp.array(num_warmup)
        )

        # check if we are running in vectorized mode
        is_vectorized = jnp.shape(rng_key) != ()

        # initialize model if it exists, and if so, use it to get initial parameters
        if self.logprior_and_loglik is None:
            if self._model is not None:
                if is_vectorized:
                    rng_key, rng_key_init = jnp.swapaxes(
                        jax.vmap(random.split)(rng_key), 0, 1
                    )
                else:
                    rng_key, rng_key_init = random.split(rng_key)

                (
                    new_params,
                    self._potential_fn,
                    self._postprocess_fn
                ) = initialization.init_model(
                    self._model, rng_key_init, model_args, model_kwargs
                )
                if initial_params is None:
                    initial_params = new_params

                # initialize the logprior_and_loglik function
                self.logprior_and_loglik = partial(
                    tempering.model_logprior_and_loglik,
                    self._model,
                    model_args,
                    model_kwargs
                )
            elif self._potential_fn is not None:
                self.logprior_and_loglik = lambda x: (-self._potential_fn(x), 0.)
            else:
                raise ValueError(
                    "You need to provide a model, a logprior_and_loglik, or a " \
                    "potential function"
                )

        # maybe optimize the initial parameters
        if self.optimize_init_params:
            if is_vectorized:
                raise NotImplementedError(
                    "Optimizing parameters for vectorized chains is" \
                    "currently not supported."
                )
            settings = (
                self.optimize_init_params
                if isinstance(self.optimize_init_params, dict)
                else {}
            )
            initial_params, _ = initialization.optimize_init_params(
                self.logprior_and_loglik,
                initial_params,
                self.init_inv_temp,
                **settings
            )

        # initialize state and return
        return self.init_state(initial_params, rng_key)


    @property
    def sample_field(self):
        return "x"


    @property
    def model(self):
        return self._model


    @abstractmethod
    def sample_single_chain(
            self,
            state: AutoMCMCState,
            model_args: tuple,
            model_kwargs: dict,
            do_adapt_after_step: bool | None
        ) -> AutoMCMCState:
        """
        Execute a single step of the sampler.

        .. important:: Implementations may assume that the `state` argument has
            all fresh buffers. Likewise, implementations must enforce that all
            buffers are fresh after a call to this function (even if adaptation
            was carried out in that round!).

        :param state: Current state.
        :param model_args: Arguments provided to the model.
        :param model_kwargs: Keyword arguments provided to the model.
        :param do_adapt_after_step: Optionally pass a flag to enable or disable
            after step adaptation. If `None`, it is set according to
            :meth:`is_adapt_round`.
        :return: The updated state.
        """
        pass


    def sample(
            self,
            state: AutoMCMCState,
            model_args: tuple,
            model_kwargs: dict,
            do_adapt_after_step: bool | None = None
        ) -> AutoMCMCState:
        """
        Execute a single step of the sampler, automatically vectorizing the
        call if requested via `chain_method="vectorized"`.

        :param state: Current state.
        :param model_args: Arguments provided to the model.
        :param model_kwargs: Keyword arguments provided to the model.
        :param do_adapt_after_step: Optionally pass a flag to enable or disable
            after step adaptation. Default is `None`, in which case adaptation
            is set according to :meth:`is_adapt_round`.
        :return: The updated state.
        """
        return self._step_fn(
            state, model_args, model_kwargs, do_adapt_after_step
        )


    def get_diagnostics_str(self, state):
        return "avg_ss={:.1e}, rr={:.2f}, ap={:.2f}, lj={: .1e}".format(
            state.round_stats.step_size_stats.mean_step_size,
            state.round_stats.rev_rate,
            state.round_stats.mean_acc_prob,
            state.log_joint
        )


    def postprocess_fn(self, model_args, model_kwargs):
        if self._postprocess_fn is None:
            return numpyro.util.identity
        return self._postprocess_fn(*model_args, **model_kwargs)


    def kinetic_energy_fn(self, state: AutoMCMCState) -> jax.Array:
        """
        Computes the potential energy for any auxiliary variables. The default
        implementation assumes that the `sample` method only modifies the sign
        of auxiliary variables, and also that their distribution is symmetric
        to sign flips (this is true for autoRWMH, for example). In this case,
        the kinetic energy term cancels in the acceptance ratio so we can
        simply ignore it.

        :param state: Current state.
        :return: Kinetic energy.
        """
        return jnp.zeros((), state.p_flat.dtype)


    def refresh_aux_vars(self, state: AutoMCMCState) -> AutoMCMCState:
        """
        Gibbs update for any auxiliary variables of the sampler that admit
        i.i.d. sampling. By default, this only updates the possibly randomized
        preconditioner state.

        .. note: Markovian updates to auxiliary variables should be part of the
            sample method, not implemented here.

        :param state: Current state.
        :return: State with updated auxiliary variables.
        """
        rng_key, precond_key = jax.random.split(state.rng_key)
        precond_state = self.preconditioner.maybe_alter_precond_state(
            state.base_precond_state, precond_key
        )
        return state.replace(rng_key = rng_key, precond_state=precond_state)


    # currently this is non-trivial only for constrained samplers
    def postprocess_logprior_and_loglik(self, state, log_prior, log_lik):
        return log_prior, log_lik


    def update_kinetic_energy(
            self,
            state: AutoMCMCState,
        ) -> AutoMCMCState:
        """
        Update log densities assuming only the momentum part of the state
        changed.

        :param state: Current state.
        :return: Updated state.
        """
        return state.replace(kinetic_energy = self.kinetic_energy_fn(state))


    def update_log_prior_log_lik(
            self,
            state: AutoMCMCState,
        ) -> AutoMCMCState:
        """
        Update log prior and log likelihood.

        :param state: Current state.
        :return: Updated state.
        """
        # get logprior and loglik, then apply any postprocessing
        new_log_prior, new_log_lik = self.logprior_and_loglik(state.x)
        new_log_prior, new_log_lik = self.postprocess_logprior_and_loglik(
            state, new_log_prior, new_log_lik
        )

        # replace state with updated values and return
        return state.replace(log_prior = new_log_prior, log_lik = new_log_lik)


    def update_log_densities(
            self,
            state: AutoMCMCState,
        ) -> AutoMCMCState:
        """
        Update the log-prior, log-likelihood, and kinetic energy.

        :param state: Current state.
        :return: Updated state.
        """
        return self.update_kinetic_energy(self.update_log_prior_log_lik(state))


    def is_adapt_round(self, current_round: ArrayLike) -> jax.Array:
        """
        Check if we are still in the adaptation rounds. Note that this always
        returns `False` when `num_warmup=0` is passed during initialization, as
        `self.adapt_rounds=0` in that case.
        """
        return current_round <= self.adapt_rounds


    def is_time_to_adapt(self, counters: statistics.Counters) -> jax.Array:
        """
        Check if we should do end-of-round adaptation.
        """
        current_round = utils.current_round(counters.n_samples)
        last_step = utils.n_steps_in_round(current_round)
        return jnp.logical_and(
            self.is_adapt_round(current_round), # are we still adapting?
            counters.round_step == last_step    # are we at the end of a round?
        )


    # Update sampler parameters using the adaptation statitics of a round
    def adapt_after_round(self, state: AutoMCMCState) -> AutoMCMCState:
        base_step_size = state.base_step_size
        base_precond_state = state.base_precond_state
        round_stats = state.round_stats
        counters = state.counters
        n_samples_in_round = counters.round_step

        # adapt step size
        new_base_step_size = self.selector.adapt_base_step_size_after_round(
            base_step_size, round_stats.step_size_stats
        )

        # adapt preconditioner
        new_base_precond_state = preconditioning.adapt_base_precond_state(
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

        # reset round step counter, empty the adapt recorder
        state = state.replace(
            base_step_size = new_base_step_size,
            base_precond_state = new_base_precond_state,
            round_stats = statistics.empty_round_stats(round_stats),
            counters = counters._replace(
                round_step = jnp.zeros_like(counters.round_step)
            )
        )

        # After preconditioner is adapted, the kinetic energy becomes stale. This
        # is technically a problem because it breaks the contract for
        # `sample_single_chain`, which commits to keeping things fresh. In practice
        # though, this is not a problem because all samplers either
        #   1) iid refresh p_flat at beginning of a step (almost all), or
        #   2) dont adapt kinetic energy (deterministic scan slicer)
        # In any case, the cost of "overdoing" it is asymptotically irrelevant
        # since this is called only once per round
        # Note: `refresh_aux_vars` is needed to get an updated `precond_state`
        # from the newly adapted `base_precond_state`
        return self.update_kinetic_energy(self.refresh_aux_vars(state))


    def maybe_adapt_after_round(self, state: AutoMCMCState) -> AutoMCMCState:
        """
        Round-based adaptation.

        Currently, this updates `base_step_size` and `base_precond_state`.
        At the end, it empties the `RoundStats` recorder.

        :param state: Current state.
        :param force: Should adaptation be forced regardless of round status?
        :return: Possibly updated state.
        """
        return jax.lax.cond(
            # note: fields in `state.counters` are guaranteed to be singletons
            # under vectorized sampling, so this `lax.cond` (lazy eval) is NOT
            # replaced by a `lax.select` (eager eval) in that setting.
            self.is_time_to_adapt(state.counters),
            self.adapt_after_round,
            numpyro.util.identity,
            state
        )
