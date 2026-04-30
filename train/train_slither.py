# train/train_slither.py
from envs.slither_env import SlitherEnv
from stable_baselines3 import PPO

if __name__ == "__main__":
    env = SlitherEnv()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99
    )
    model.learn(total_timesteps=5_000_000)
    model.save("models/ppo_slither_ultra")
    env.close()
