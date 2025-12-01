import numpy as np
import random
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt
from collections import defaultdict


class BaseAgent:
    """Classe de base pour tous les agents"""
    
    def __init__(self, action_space, state_shape: Tuple[int, int]):
        """
        Initialise l'agent
        
        Args:
            action_space: Espace d'actions
            state_shape: Forme de l'état (lignes, colonnes)
        """
        self.action_space = action_space
        self.state_shape = state_shape
        self.total_rewards = []
        self.episode_lengths = []
        
    def choose_action(self, observation: np.ndarray) -> int:
        """
        Choisit une action basée sur l'observation
        
        Args:
            observation: État observé
            
        Returns:
            Action choisie
        """
        raise NotImplementedError("Cette méthode doit être implémentée par la sous-classe")
    
    def learn(self, *args, **kwargs):
        """Méthode d'apprentissage"""
        pass
    
    def update(self, *args, **kwargs):
        """Mise à jour de l'agent"""
        pass
    
    def reset(self):
        """Réinitialise l'agent pour un nouvel épisode"""
        pass
    
    def plot_performance(self):
        """Affiche les performances de l'agent"""
        if not self.total_rewards:
            print("Aucune donnée de performance disponible")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Récompenses totales
        axes[0].plot(self.total_rewards, alpha=0.6, linewidth=0.8)
        axes[0].set_xlabel('Épisode')
        axes[0].set_ylabel('Récompense totale')
        axes[0].set_title('Récompenses par épisode')
        axes[0].grid(True, alpha=0.3)
        
        # Longueur des épisodes
        axes[1].plot(self.episode_lengths, alpha=0.6, linewidth=0.8, color='orange')
        axes[1].set_xlabel('Épisode')
        axes[1].set_ylabel('Longueur de l\'épisode')
        axes[1].set_title('Durée des épisodes')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class RandomAgent(BaseAgent):
    """Agent qui choisit des actions aléatoires"""
    
    def __init__(self, action_space, state_shape: Tuple[int, int]):
        super().__init__(action_space, state_shape)
        self.name = "Random Agent"
    
    def choose_action(self, observation: np.ndarray) -> int:
        """
        Choisit une action aléatoire
        
        Args:
            observation: État observé (non utilisé)
            
        Returns:
            Action aléatoire
        """
        return self.action_space.sample()


class ValueIterationAgent(BaseAgent):
    """Agent utilisant l'itération de valeur pour trouver la politique optimale"""
    
    def __init__(self, action_space, state_shape: Tuple[int, int], 
                 goal_pos: Tuple[int, int], obstacles: list,
                 gamma: float = 0.99, theta: float = 1e-6):
        """
        Initialise l'agent d'itération de valeur
        
        Args:
            action_space: Espace d'actions
            state_shape: Forme de l'état
            goal_pos: Position du but
            obstacles: Liste des obstacles
            gamma: Facteur d'actualisation
            theta: Seuil de convergence
        """
        super().__init__(action_space, state_shape)
        self.name = "Value Iteration Agent"
        self.goal_pos = goal_pos
        self.obstacles = obstacles
        self.gamma = gamma
        self.theta = theta
        
        # Initialiser la fonction de valeur
        rows, cols = state_shape
        self.V = np.zeros((rows, cols))
        self.policy = np.zeros((rows, cols), dtype=int)
        
        # Historique de convergence
        self.delta_history = []
        self.V_history = []
        
    def value_iteration(self, env, max_iterations: int = 1000):
        """
        Exécute l'algorithme d'itération de valeur
        
        Args:
            env: Environnement
            max_iterations: Nombre maximum d'itérations
        """
        print("Démarrage de l'itération de valeur...")
        rows, cols = self.state_shape
        
        for iteration in range(max_iterations):
            delta = 0
            new_V = self.V.copy()
            
            # Parcourir tous les états
            for i in range(rows):
                for j in range(cols):
                    state = (i, j)
                    
                    # Si c'est le but ou un obstacle, passer
                    if state == self.goal_pos or state in self.obstacles:
                        continue
                    
                    # Calculer la valeur pour chaque action
                    action_values = []
                    
                    for action in range(self.action_space.n):
                        # Simuler l'action
                        if action == 0:  # Haut
                            next_state = (max(0, i-1), j)
                        elif action == 1:  # Droite
                            next_state = (i, min(cols-1, j+1))
                        elif action == 2:  # Bas
                            next_state = (min(rows-1, i+1), j)
                        elif action == 3:  # Gauche
                            next_state = (i, max(0, j-1))
                        
                        # Calculer la récompense
                        reward = self._calculate_reward(state, next_state, env)
                        
                        # Valeur de Bellman
                        value = reward + self.gamma * self.V[next_state]
                        action_values.append(value)
                    
                    # Mettre à jour la valeur de l'état
                    if action_values:
                        new_V[i, j] = max(action_values)
                    
                    # Mettre à jour delta
                    delta = max(delta, abs(new_V[i, j] - self.V[i, j]))
            
            # Mettre à jour la fonction de valeur
            self.V = new_V
            self.V_history.append(self.V.copy())
            self.delta_history.append(delta)
            
            # Vérifier la convergence
            if delta < self.theta:
                print(f"Convergence atteinte après {iteration + 1} itérations")
                break
            
            if (iteration + 1) % 100 == 0:
                print(f"Itération {iteration + 1}, delta: {delta:.6f}")
        
        # Extraire la politique optimale
        self._extract_policy(env)
        
        print("Itération de valeur terminée!")
    
    def _calculate_reward(self, state: Tuple[int, int], next_state: Tuple[int, int], env) -> float:
        """
        Calcule la récompense pour une transition
        
        Args:
            state: État actuel
            next_state: Prochain état
            env: Environnement
            
        Returns:
            Récompense
        """
        # Si c'est le but
        if next_state == self.goal_pos:
            return env.goal_reward
        
        # Si c'est un obstacle
        if next_state in self.obstacles:
            return env.obstacle_penalty
        
        # Pénalité par pas
        return env.step_penalty
    
    def _extract_policy(self, env):
        """Extrait la politique optimale à partir de la fonction de valeur"""
        rows, cols = self.state_shape
        
        for i in range(rows):
            for j in range(cols):
                state = (i, j)
                
                # Si c'est le but ou un obstacle, action arbitraire
                if state == self.goal_pos or state in self.obstacles:
                    self.policy[i, j] = 0
                    continue
                
                # Trouver la meilleure action
                best_action = None
                best_value = -np.inf
                
                for action in range(self.action_space.n):
                    # Simuler l'action
                    if action == 0:  # Haut
                        next_state = (max(0, i-1), j)
                    elif action == 1:  # Droite
                        next_state = (i, min(cols-1, j+1))
                    elif action == 2:  # Bas
                        next_state = (min(rows-1, i+1), j)
                    elif action == 3:  # Gauche
                        next_state = (i, max(0, j-1))
                    
                    # Calculer la valeur
                    reward = self._calculate_reward(state, next_state, env)
                    value = reward + self.gamma * self.V[next_state]
                    
                    if value > best_value:
                        best_value = value
                        best_action = action
                
                self.policy[i, j] = best_action if best_action is not None else 0
    
    def choose_action(self, observation: np.ndarray) -> int:
        """
        Choisit une action selon la politique optimale
        
        Args:
            observation: Position de l'agent
            
        Returns:
            Action optimale
        """
        row, col = observation
        return self.policy[row, col]
    
    def plot_convergence(self):
        """Affiche la convergence de l'algorithme"""
        if not self.delta_history:
            print("Aucune donnée de convergence disponible")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Courbe de convergence
        axes[0].plot(self.delta_history, linewidth=2)
        axes[0].set_xlabel('Itération')
        axes[0].set_ylabel('Delta (changement maximal)')
        axes[0].set_title('Convergence de l\'Itération de Valeur')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')
        
        # Valeur de l'état de départ
        if self.V_history:
            start_values = [V[0, 0] for V in self.V_history]
            axes[1].plot(start_values, linewidth=2, color='orange')
            axes[1].set_xlabel('Itération')
            axes[1].set_ylabel('Valeur de l\'état (0,0)')
            axes[1].set_title('Évolution de la valeur de l\'état de départ')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class QLearningAgent(BaseAgent):
    """Agent utilisant Q-Learning pour apprendre en ligne"""
    
    def __init__(self, action_space, state_shape: Tuple[int, int],
                 learning_rate: float = 0.1, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_decay: float = 0.995,
                 min_epsilon: float = 0.01):
        """
        Initialise l'agent Q-Learning
        
        Args:
            action_space: Espace d'actions
            state_shape: Forme de l'état
            learning_rate: Taux d'apprentissage
            gamma: Facteur d'actualisation
            epsilon: Taux d'exploration initial
            epsilon_decay: Décroissance d'epsilon
            min_epsilon: Valeur minimale d'epsilon
        """
        super().__init__(action_space, state_shape)
        self.name = "Q-Learning Agent"
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Initialiser la table Q
        rows, cols = state_shape
        self.q_table = np.zeros((rows, cols, action_space.n))
        
        # Historique
        self.epsilon_history = []
    
    def choose_action(self, observation: np.ndarray) -> int:
        """
        Choisit une action selon la politique epsilon-greedy
        
        Args:
            observation: Position de l'agent
            
        Returns:
            Action choisie
        """
        row, col = observation
        
        # Exploration
        if np.random.random() < self.epsilon:
            return self.action_space.sample()
        
        # Exploitation
        return np.argmax(self.q_table[row, col])
    
    def learn(self, state: np.ndarray, action: int, 
              reward: float, next_state: np.ndarray, done: bool):
        """
        Met à jour la table Q
        
        Args:
            state: État actuel
            action: Action prise
            reward: Récompense reçue
            next_state: Prochain état
            done: Si l'épisode est terminé
        """
        row, col = state
        next_row, next_col = next_state
        
        # Valeur Q actuelle
        current_q = self.q_table[row, col, action]
        
        if done:
            target = reward
        else:
            # Valeur Q maximale du prochain état
            max_next_q = np.max(self.q_table[next_row, next_col])
            target = reward + self.gamma * max_next_q
        
        # Mise à jour de la table Q
        self.q_table[row, col, action] = current_q + self.learning_rate * (target - current_q)
    
    def update_epsilon(self):
        """Met à jour le taux d'exploration"""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)
    
    def get_value_function(self) -> np.ndarray:
        """Extrait la fonction de valeur de la table Q"""
        return np.max(self.q_table, axis=2)
    
    def get_policy(self) -> np.ndarray:
        """Extrait la politique de la table Q"""
        return np.argmax(self.q_table, axis=2)