#!/usr/bin/env python3
"""
Module d'entraînement pour GridWorld RL
"""

import numpy as np
import matplotlib.pyplot as plt
from environment.gridworld_env import GridWorldEnv
from agents.base_agent import QLearningAgent
import time
import os


class Trainer:
    """Classe pour gérer l'entraînement des agents"""
    
    def __init__(self, config=None):
        """Initialise le trainer"""
        self.config = config or self.default_config()
        self.env = None
        self.agent = None
        
    def default_config(self):
        """Configuration par défaut"""
        return {
            'grid_size': (6, 6),
            'start_pos': (0, 0),
            'goal_pos': (5, 5),
            'obstacles': [(1, 1), (2, 3), (3, 2), (4, 4)],
            'step_penalty': -0.1,
            'goal_reward': 1.0,
            'obstacle_penalty': -1.0,
            'max_steps': 100,
            'num_episodes': 1000,
            'learning_rate': 0.1,
            'gamma': 0.95,
            'epsilon': 1.0,
            'epsilon_decay': 0.995,
            'min_epsilon': 0.01
        }
    
    def setup_environment(self):
        """Configure l'environnement"""
        print("Configuration de l'environnement...")
        
        self.env = GridWorldEnv(
            grid_size=self.config['grid_size'],
            start_pos=self.config['start_pos'],
            goal_pos=self.config['goal_pos'],
            obstacles=self.config['obstacles'],
            step_penalty=self.config['step_penalty'],
            goal_reward=self.config['goal_reward'],
            obstacle_penalty=self.config['obstacle_penalty'],
            max_steps=self.config['max_steps'],
            render_mode=None  # Pas de rendu pendant l'entraînement
        )
        
        print(f" Environnement créé: {self.env.grid_size[0]}x{self.env.grid_size[1]}")
    
    def setup_agent(self):
        """Configure l'agent"""
        print("Configuration de l'agent Q-Learning...")
        
        self.agent = QLearningAgent(
            action_space=self.env.action_space,
            state_shape=self.env.grid_size,
            learning_rate=self.config['learning_rate'],
            gamma=self.config['gamma'],
            epsilon=self.config['epsilon'],
            epsilon_decay=self.config['epsilon_decay'],
            min_epsilon=self.config['min_epsilon']
        )
        
        print(f" Agent créé")
        print(f"   Learning rate: {self.config['learning_rate']}")
        print(f"   Gamma: {self.config['gamma']}")
        print(f"   Epsilon initial: {self.config['epsilon']}")
    
    def train_episode(self):
        """Exécute un épisode d'entraînement"""
        obs, info = self.env.reset()
        total_reward = 0
        steps = 0
        
        while True:
            # Choisir une action
            action = self.agent.choose_action(obs)
            
            # Exécuter l'action
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Apprendre de l'expérience
            self.agent.learn(obs, action, reward, next_obs, terminated or truncated)
            
            # Mettre à jour
            obs = next_obs
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        # Mettre à jour epsilon
        self.agent.update_epsilon()
        
        return total_reward, steps
    
    def train(self):
        """Exécute l'entraînement complet"""
        print("\n" + "="*60)
        print(" DÉMARRAGE DE L'ENTRAÎNEMENT Q-LEARNING")
        print("="*60)
        
        # Initialiser
        self.setup_environment()
        self.setup_agent()
        
        # Variables pour suivre les progrès
        training_rewards = []
        
        print(f"\n Objectif: {self.config['num_episodes']} épisodes")
        print(" Entraînement en cours...")
        
        for episode in range(self.config['num_episodes']):
            # Entraîner un épisode
            episode_reward, episode_steps = self.train_episode()
            training_rewards.append(episode_reward)
            self.agent.total_rewards.append(episode_reward)
            self.agent.episode_lengths.append(episode_steps)
            
            # Afficher la progression
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(training_rewards[-100:])
                print(f"  Épisode {episode + 1}/{self.config['num_episodes']}, "
                      f"Reward moyen: {avg_reward:.2f}, "
                      f"Epsilon: {self.agent.epsilon:.3f}")
        
        print("\n Entraînement terminé!")
        
        return {
            'training_rewards': training_rewards,
            'agent': self.agent,
            'config': self.config
        }
    
    def plot_training_results(self):
        """Affiche les résultats de l'entraînement"""
        if not self.agent or not self.agent.total_rewards:
            print(" Aucun résultat à afficher")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Récompenses d'entraînement
        training_rewards = self.agent.total_rewards
        axes[0, 0].plot(training_rewards, alpha=0.6, linewidth=0.8)
        axes[0, 0].set_xlabel('Épisode')
        axes[0, 0].set_ylabel('Récompense')
        axes[0, 0].set_title('Récompenses pendant l\'entraînement')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Ajouter une moyenne glissante
        window_size = 50
        if len(training_rewards) >= window_size:
            moving_avg = np.convolve(
                training_rewards, 
                np.ones(window_size)/window_size, 
                mode='valid'
            )
            axes[0, 0].plot(
                range(window_size-1, len(training_rewards)), 
                moving_avg, 
                color='red', 
                linewidth=2, 
                label=f'Moyenne sur {window_size} épisodes'
            )
            axes[0, 0].legend()
        
        # 2. Évolution d'epsilon
        if hasattr(self.agent, 'epsilon_history') and self.agent.epsilon_history:
            axes[0, 1].plot(self.agent.epsilon_history, linewidth=2, color='green')
            axes[0, 1].set_xlabel('Épisode')
            axes[0, 1].set_ylabel('Epsilon')
            axes[0, 1].set_title('Décroissance du taux d\'exploration')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].set_yscale('log')
        
        # 3. Longueur des épisodes
        if hasattr(self.agent, 'episode_lengths') and self.agent.episode_lengths:
            axes[1, 0].plot(self.agent.episode_lengths, alpha=0.6, linewidth=0.8, color='orange')
            axes[1, 0].set_xlabel('Épisode')
            axes[1, 0].set_ylabel('Longueur')
            axes[1, 0].set_title('Longueur des épisodes')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Moyenne glissante
            if len(self.agent.episode_lengths) >= window_size:
                moving_avg_len = np.convolve(
                    self.agent.episode_lengths,
                    np.ones(window_size)/window_size,
                    mode='valid'
                )
                axes[1, 0].plot(
                    range(window_size-1, len(self.agent.episode_lengths)),
                    moving_avg_len,
                    color='red',
                    linewidth=2
                )
        
        # 4. Fonction de valeur finale
        if hasattr(self.agent, 'get_value_function'):
            value_function = self.agent.get_value_function()
            # Créer un graphique simple
            axes[1, 1].imshow(value_function, cmap='RdYlGn', interpolation='nearest')
            axes[1, 1].set_title('Fonction de Valeur Apprise')
            axes[1, 1].set_xlabel('Colonne')
            axes[1, 1].set_ylabel('Ligne')
            plt.colorbar(axes[1, 1].images[0], ax=axes[1, 1])
        
        plt.tight_layout()
        plt.show()
    
    def demo_trained_agent(self, num_episodes=3):
        """Démontre l'agent entraîné"""
        if not self.agent:
            print(" Aucun agent entraîné disponible")
            return
        
        print("\n" + "="*60)
        print(" DÉMONSTRATION DE L'AGENT ENTRÂINÉ")
        print("="*60)
        
        # Créer un nouvel environnement avec rendu
        demo_env = GridWorldEnv(
            grid_size=self.config['grid_size'],
            start_pos=self.config['start_pos'],
            goal_pos=self.config['goal_pos'],
            obstacles=self.config['obstacles'],
            render_mode='human',
            max_steps=50
        )
        
        original_epsilon = self.agent.epsilon
        self.agent.epsilon = 0.0  # Pas d'exploration
        
        for episode in range(num_episodes):
            print(f"\n Épisode de démo {episode + 1}/{num_episodes}")
            
            obs, info = demo_env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                action = self.agent.choose_action(obs)
                obs, reward, terminated, truncated, info = demo_env.step(action)
                
                total_reward += reward
                steps += 1
                
                action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
                print(f"  Step {steps}: {action_symbols[action]} | "
                      f"Reward: {reward:6.2f} | Position: {obs}")
                
                if terminated:
                    if obs[0] == demo_env.goal_pos[0] and obs[1] == demo_env.goal_pos[1]:
                        print("   But atteint!")
                    else:
                        print("   Obstacle!")
                    break
                elif truncated:
                    print("   Timeout!")
                    break
                
                time.sleep(0.2)  # Ralentir pour la visualisation
            
            print(f"   Récompense totale: {total_reward:.2f}")
            print(f"   Nombre de steps: {steps}")
            
            if episode < num_episodes - 1:
                time.sleep(1)
        
        # Restaurer epsilon
        self.agent.epsilon = original_epsilon
        
        # Visualiser la fonction de valeur apprise
        if hasattr(self.agent, 'get_value_function'):
            value_function = self.agent.get_value_function()
            demo_env.visualize_value_state(value_function, "Fonction de Valeur Apprise (Q-Learning)")
        
        demo_env.close()


def main():
    """Fonction principale d'entraînement"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Entraînement Q-Learning')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Nombre d\'épisodes d\'entraînement')
    parser.add_argument('--demo', action='store_true',
                       help='Démontrer l\'agent après entraînement')
    parser.add_argument('--quick', action='store_true',
                       help='Mode rapide avec moins d\'épisodes')
    
    args = parser.parse_args()
    
    trainer = Trainer()
    
    if args.quick:
        # Mode rapide avec moins d'épisodes
        trainer.config['num_episodes'] = 200
        trainer.config['grid_size'] = (4, 4)
        trainer.config['max_steps'] = 30
        print(" Mode rapide activé (4x4 grid, 200 épisodes)")
    elif args.episodes:
        trainer.config['num_episodes'] = args.episodes
    
    # Entraîner le modèle
    results = trainer.train()
    
    # Afficher les résultats
    trainer.plot_training_results()
    
    if args.demo:
        # Démontrer l'agent
        trainer.demo_trained_agent(num_episodes=2 if args.quick else 3)
    
    print("\n Programme d'entraînement terminé!")


if __name__ == "__main__":
    main()