import unittest

import jax
from jax import numpy as jnp

from automcmc import statistics

def loop_fn(carry, x_flat):
    counters, round_stats = carry
    counters, round_stats = statistics.record_post_sample_stats(
        counters,
        round_stats,
        1.0,
        1.0,
        True,
        x_flat
    )
    return (counters, round_stats), None

class TestStatistics(unittest.TestCase):

    def test_online_mean_var(self):
        dim = 4
        n_samples = 32
        xs = jax.random.normal(jax.random.key(5), (n_samples, dim))

        # test diag case
        counters = statistics.Counters()
        round_stats = statistics.make_round_stats(
            statistics.StepSizeStats, jnp.ones(dim), (dim,)
        )
        counters, round_stats = jax.lax.scan(
            loop_fn,
            (counters, round_stats),
            xs= xs
        )[0]
        self.assertEqual(n_samples, counters.round_step)
        self.assertTrue(
            jnp.allclose(
                round_stats.sample_mean,
                xs.mean(axis=0),
                atol = 0.0001
            )
        )
        self.assertTrue(
            jnp.allclose(
                round_stats.sample_var,
                xs.var(axis=0),
                rtol=0.001
            )
        )

        # test dense case
        counters = statistics.Counters()
        round_stats = statistics.make_round_stats(
            statistics.StepSizeStats, jnp.ones(dim), (dim,dim)
        )
        counters, round_stats = jax.lax.scan(
            loop_fn,
            (counters, round_stats),
            xs= xs
        )[0]
        self.assertEqual(n_samples, counters.round_step)
        self.assertTrue(
            jnp.allclose(
                round_stats.sample_mean,
                xs.mean(axis=0),
                atol = 0.0001
            )
        )
        self.assertTrue(
            jnp.allclose(
                round_stats.sample_var,
                jnp.cov(xs, rowvar=False, bias=True),
                atol=0.001,
            )
        )



if __name__ == '__main__':
    unittest.main()
