import jax
import jax.numpy as jnp

from sakana_env import boids, env


def test_reset_observe_step_shapes():
    cfg = env.EnvConfig(
        n_fish=4,
        n_predators=1,
        n_food=8,
        k_neighbors=2,
        max_steps=8,
    )
    key = jax.random.PRNGKey(0)
    state = env.reset(key, cfg)

    obs = env.observe(state, cfg)
    assert obs.shape == (cfg.n_fish, env.obs_dim(cfg))

    actions = boids.boids_action(state, cfg)
    assert actions.shape == (cfg.n_fish, 2)

    key, step_key = jax.random.split(key)
    next_state, rewards, done = env.step(state, actions, step_key, cfg)
    assert next_state.fish_pos.shape == (cfg.n_fish, 2)
    assert rewards.shape == (cfg.n_fish,)
    assert jnp.asarray(done).shape == ()


def test_inactive_food_is_not_visible():
    cfg = env.EnvConfig(n_fish=2, n_predators=0, n_food=1, k_neighbors=1, n_food_obs=1)
    state = env.reset(jax.random.PRNGKey(1), cfg)._replace(
        fish_pos=jnp.array([[1.0, 1.0], [8.0, 8.0]]),
        food_pos=jnp.array([[1.5, 1.0]]),
        food_active=jnp.array([False]),
    )

    obs = env.observe(state, cfg)
    food_start = 4 + 4 * cfg.k_neighbors
    assert jnp.all(obs[:, food_start:food_start + 2] == 0)
    assert jnp.all(obs[:, food_start + 2] == 0)


def test_dead_fish_is_not_visible_as_neighbor():
    cfg = env.EnvConfig(n_fish=2, n_predators=0, n_food=1, k_neighbors=1)
    state = env.reset(jax.random.PRNGKey(6), cfg)._replace(
        fish_pos=jnp.array([[1.0, 1.0], [1.5, 1.0]]),
        fish_vel=jnp.array([[0.0, 0.0], [2.0, 1.0]]),
        fish_alive=jnp.array([True, False]),
    )

    obs = env.observe(state, cfg)
    neighbor_start = 4
    assert jnp.all(obs[0, neighbor_start:neighbor_start + 4] == 0)


def test_one_food_rewards_only_lowest_index_fish_on_tie():
    cfg = env.EnvConfig(
        n_fish=2,
        n_predators=0,
        n_food=1,
        k_neighbors=1,
        food_respawn_prob=0.0,
        reward_schooling=0.0,
        reward_time_penalty=0.0,
    )
    state = env.reset(jax.random.PRNGKey(2), cfg)._replace(
        fish_pos=jnp.array([[5.0, 5.0], [5.0, 5.0]]),
        food_pos=jnp.array([[5.0, 5.0]]),
    )

    _, rewards, _ = env.step(
        state, jnp.zeros((cfg.n_fish, 2)), jax.random.PRNGKey(3), cfg
    )
    assert jnp.allclose(rewards, jnp.array([cfg.reward_food, 0.0]))


def test_eaten_food_respawns_at_fresh_position():
    cfg = env.EnvConfig(
        n_fish=2,
        n_predators=0,
        n_food=1,
        k_neighbors=1,
        food_respawn_prob=1.0,
        reward_schooling=0.0,
        reward_time_penalty=0.0,
    )
    old_food = jnp.array([[3.0, 3.0]])
    state = env.reset(jax.random.PRNGKey(4), cfg)._replace(
        fish_pos=jnp.array([[3.0, 3.0], [10.0, 10.0]]),
        food_pos=old_food,
    )

    next_state, _, _ = env.step(
        state, jnp.zeros((cfg.n_fish, 2)), jax.random.PRNGKey(5), cfg
    )
    assert bool(next_state.food_active[0])
    assert not jnp.allclose(next_state.food_pos, old_food)
