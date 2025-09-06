#!/usr/bin/env python3
"""
Reinforcement Learning Experiment - Additional XBOM test case

Tests additional patterns:
- Relative imports
- Dynamic file paths 
- Multiple config formats
- Complex environment variable usage
"""

import os
import sys
import json
import pickle
import configparser
from pathlib import Path

# Standard ML imports
import numpy as np
import gym
import torch
import torch.nn as nn
import torch.optim as optim

# Test relative imports
from .utils import reward_utils
from ..common.logging import setup_logger


class PolicyNetwork(nn.Module):
    """Simple policy network for RL agent"""
    
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64), 
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, state):
        return self.network(state)


def load_environment_config():
    """Load configuration from multiple sources and environment"""
    config = {}
    
    # Load from INI file
    config_parser = configparser.ConfigParser()
    config_file = os.getenv('RL_CONFIG_FILE', 'configs/rl_config.ini')
    config_parser.read(config_file)
    
    # Environment-specific settings
    config['env_name'] = os.getenv('GYM_ENV_NAME', 'CartPole-v1')
    config['episodes'] = int(os.getenv('NUM_EPISODES', '1000'))
    config['learning_rate'] = float(os.getenv('LR', '0.001'))
    config['gamma'] = float(os.getenv('GAMMA', '0.99'))
    
    # GPU settings
    config['device'] = 'cuda' if torch.cuda.is_available() and os.getenv('USE_CUDA', 'true').lower() == 'true' else 'cpu'
    
    return config


def save_checkpoint(model, optimizer, episode, rewards, filepath):
    """Save training checkpoint"""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'episode': episode,
        'rewards': rewards,
        'timestamp': np.datetime64('now')
    }
    
    # Use pickle for complex objects
    with open(filepath, 'wb') as f:
        pickle.dump(checkpoint, f)


def log_metrics(episode_rewards, output_dir):
    """Log training metrics to files"""
    
    # Save rewards to CSV
    rewards_file = Path(output_dir) / 'episode_rewards.csv'
    np.savetxt(rewards_file, episode_rewards, delimiter=',', 
               header='episode,reward', comments='')
    
    # Save summary statistics
    stats = {
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'min_reward': float(np.min(episode_rewards)),
        'max_reward': float(np.max(episode_rewards)),
        'total_episodes': len(episode_rewards)
    }
    
    stats_file = Path(output_dir) / 'training_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)


def run_training(config, output_dir):
    """Main training loop"""
    
    # Set seeds - multiple random number generators
    seed = config.get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create environment
    env = gym.make(config['env_name'])
    env.seed(seed)
    
    # Initialize policy network
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    policy = PolicyNetwork(state_dim, action_dim).to(config['device'])
    optimizer = optim.Adam(policy.parameters(), lr=config['learning_rate'])
    
    # Training loop
    episode_rewards = []
    
    for episode in range(config['episodes']):
        state = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Get action from policy
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(config['device'])
            action_probs = policy(state_tensor)
            action = torch.multinomial(action_probs, 1).item()
            
            # Take step in environment
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            state = next_state
        
        episode_rewards.append(episode_reward)
        
        # Save checkpoint periodically
        if episode % 100 == 0:
            checkpoint_path = Path(output_dir) / f'checkpoint_episode_{episode}.pkl'
            save_checkpoint(policy, optimizer, episode, episode_rewards, checkpoint_path)
    
    # Log final metrics
    log_metrics(episode_rewards, output_dir)
    
    return episode_rewards


def main():
    """Main experiment function"""
    # Get experiment directory from environment or default
    experiment_dir = os.getenv('EXPERIMENT_DIR', './rl_experiments')
    run_id = os.getenv('RUN_ID', f'run_{np.random.randint(10000)}')
    
    output_dir = Path(experiment_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logger('rl_experiment', output_dir / 'experiment.log')
    
    # Load configuration
    config = load_environment_config()
    logger.info(f"Starting RL experiment with config: {config}")
    
    # Run training
    rewards = run_training(config, output_dir)
    
    print(f"Training completed! Mean reward: {np.mean(rewards):.2f}")
    print(f"Results saved to: {output_dir}")


if __name__ == '__main__':
    main()