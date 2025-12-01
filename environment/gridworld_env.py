import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, List, Dict
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class GridWorldEnv(gym.Env):
    """
    Environnement GridWorld pour l'apprentissage par renforcement
    Compatible avec l'API Gymnasium
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}
    
    def __init__(self, 
                 grid_size: Tuple[int, int] = (5, 5),
                 start_pos: Tuple[int, int] = (0, 0),
                 goal_pos: Tuple[int, int] = (4, 4),
                 obstacles: List[Tuple[int, int]] = None,
                 step_penalty: float = -0.1,
                 goal_reward: float = 1.0,
                 obstacle_penalty: float = -1.0,
                 max_steps: int = 100,
                 render_mode: Optional[str] = None):
        """
        Initialise l'environnement GridWorld
        
        Args:
            grid_size: Taille de la grille (lignes, colonnes)
            start_pos: Position de départ de l'agent
            goal_pos: Position du but
            obstacles: Liste des positions d'obstacles
            step_penalty: Pénalité pour chaque pas
            goal_reward: Récompense pour atteindre le but
            obstacle_penalty: Pénalité pour toucher un obstacle
            max_steps: Nombre maximum de pas par épisode
            render_mode: Mode de rendu ('human' ou 'rgb_array')
        """
        super().__init__()
        
        # Validation des paramètres
        assert 0 <= start_pos[0] < grid_size[0], "Position de départ invalide"
        assert 0 <= start_pos[1] < grid_size[1], "Position de départ invalide"
        assert 0 <= goal_pos[0] < grid_size[0], "Position du but invalide"
        assert 0 <= goal_pos[1] < grid_size[1], "Position du but invalide"
        
        # Stocker les paramètres
        self.grid_size = grid_size
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.obstacles = obstacles if obstacles else [(1, 1), (2, 2), (3, 3)]
        self.step_penalty = step_penalty
        self.goal_reward = goal_reward
        self.obstacle_penalty = obstacle_penalty
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Espaces d'action et d'observation
        self.action_space = spaces.Discrete(4)  # 0: haut, 1: droite, 2: bas, 3: gauche
        
        # Observation: position de l'agent
        self.observation_space = spaces.Box(
            low=0,
            high=np.array([grid_size[0] - 1, grid_size[1] - 1]),
            dtype=np.int32
        )
        
        # État interne
        self.current_pos = None
        self.steps = 0
        self.last_action = None
        
        # Pour le rendu matplotlib
        self.fig = None
        self.ax = None
        # Supprimer self.texts pour éviter le problème avec text.remove()
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Réinitialise l'environnement à l'état initial
        
        Args:
            seed: Graine aléatoire
            options: Options supplémentaires
            
        Returns:
            observation: État initial
            info: Informations supplémentaires
        """
        super().reset(seed=seed)
        
        # Réinitialiser l'état
        self.current_pos = self.start_pos
        self.steps = 0
        self.last_action = None
        
        # Si render_mode est 'human', initialiser le rendu
        if self.render_mode == 'human':
            self._init_render()
        
        return self._get_obs(), self._get_info()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Exécute une action dans l'environnement
        
        Args:
            action: Action à exécuter (0-3)
            
        Returns:
            observation: Nouvel état
            reward: Récompense obtenue
            terminated: Épisode terminé
            truncated: Épisode tronqué (temps écoulé)
            info: Informations supplémentaires
        """
        # Valider l'action
        assert self.action_space.contains(action), f"Action invalide: {action}"
        
        # Sauvegarder l'action
        self.last_action = action
        
        # Calculer la nouvelle position
        new_row, new_col = self.current_pos
        
        if action == 0:  # Haut
            new_row = max(0, new_row - 1)
        elif action == 1:  # Droite
            new_col = min(self.grid_size[1] - 1, new_col + 1)
        elif action == 2:  # Bas
            new_row = min(self.grid_size[0] - 1, new_row + 1)
        elif action == 3:  # Gauche
            new_col = max(0, new_col - 1)
        
        # Mettre à jour la position
        old_pos = self.current_pos
        self.current_pos = (new_row, new_col)
        self.steps += 1
        
        # Calculer la récompense
        reward = self._calculate_reward(old_pos, self.current_pos)
        
        # Vérifier les conditions de terminaison
        terminated = self.current_pos == self.goal_pos
        truncated = self.steps >= self.max_steps
        
        # Si on est sur un obstacle, terminer aussi
        if self.current_pos in self.obstacles:
            terminated = True
        
        # Rendre si nécessaire
        if self.render_mode == 'human':
            self.render()
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()
    
    def _calculate_reward(self, old_pos: Tuple[int, int], new_pos: Tuple[int, int]) -> float:
        """
        Calcule la récompense pour un déplacement
        
        Args:
            old_pos: Ancienne position
            new_pos: Nouvelle position
            
        Returns:
            Récompense
        """
        # Si on atteint le but
        if new_pos == self.goal_pos:
            return self.goal_reward
        
        # Si on touche un obstacle
        if new_pos in self.obstacles:
            return self.obstacle_penalty
        
        # Pénalité pour chaque pas
        return self.step_penalty
    
    def _get_obs(self) -> np.ndarray:
        """
        Retourne l'observation courante
        
        Returns:
            Position de l'agent
        """
        return np.array(self.current_pos, dtype=np.int32)
    
    def _get_info(self) -> Dict:
        """
        Retourne des informations supplémentaires
        
        Returns:
            Dictionnaire d'informations
        """
        return {
            'position': self.current_pos,
            'steps': self.steps,
            'distance_to_goal': self._calculate_distance(self.current_pos, self.goal_pos),
            'last_action': self.last_action
        }
    
    def _calculate_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """
        Calcule la distance Manhattan entre deux positions
        
        Args:
            pos1: Première position
            pos2: Deuxième position
            
        Returns:
            Distance Manhattan
        """
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _init_render(self):
        """Initialise la figure matplotlib pour le rendu"""
        if self.fig is None or self.ax is None:
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            plt.ion()  # Mode interactif
            self.fig.canvas.manager.set_window_title('GridWorld Environment')
    
    def render(self):
        """
        Rendu de l'environnement avec matplotlib - VERSION CORRIGÉE
        """
        if self.render_mode not in ['human', 'rgb_array']:
            return
        
        if self.fig is None or self.ax is None:
            self._init_render()
        
        # Effacer complètement l'axe au lieu de gérer les textes individuellement
        self.ax.clear()
        
        rows, cols = self.grid_size
        
        # Dessiner la grille
        for i in range(rows + 1):
            self.ax.axhline(i, color='black', linewidth=1, alpha=0.3)
        for j in range(cols + 1):
            self.ax.axvline(j, color='black', linewidth=1, alpha=0.3)
        
        # Définir les limites
        self.ax.set_xlim(-0.1, cols)
        self.ax.set_ylim(-0.1, rows)
        self.ax.set_aspect('equal')
        self.ax.set_xticks(range(cols))
        self.ax.set_yticks(range(rows))
        self.ax.set_xticklabels(range(cols))
        self.ax.set_yticklabels(range(rows))
        self.ax.invert_yaxis()  # Pour avoir (0,0) en haut à gauche
        
        # Dessiner les éléments
        for i in range(rows):
            for j in range(cols):
                cell_pos = (i, j)
                
                # Agent
                if cell_pos == self.current_pos:
                    agent_circle = patches.Circle(
                        (j + 0.5, i + 0.5), 0.3,
                        color='blue', alpha=0.7, zorder=5
                    )
                    self.ax.add_patch(agent_circle)
                    self.ax.text(
                        j + 0.5, i + 0.5, 'A',
                        ha='center', va='center',
                        color='white', fontsize=12, fontweight='bold',
                        zorder=6
                    )
                
                # But
                elif cell_pos == self.goal_pos:
                    goal_rect = patches.Rectangle(
                        (j + 0.1, i + 0.1), 0.8, 0.8,
                        color='green', alpha=0.7, zorder=3
                    )
                    self.ax.add_patch(goal_rect)
                    self.ax.text(
                        j + 0.5, i + 0.5, 'G',
                        ha='center', va='center',
                        color='white', fontsize=12, fontweight='bold',
                        zorder=4
                    )
                
                # Obstacles
                elif cell_pos in self.obstacles:
                    obstacle_rect = patches.Rectangle(
                        (j + 0.1, i + 0.1), 0.8, 0.8,
                        color='red', alpha=0.7, zorder=3
                    )
                    self.ax.add_patch(obstacle_rect)
                    self.ax.text(
                        j + 0.5, i + 0.5, 'X',
                        ha='center', va='center',
                        color='white', fontsize=12, fontweight='bold',
                        zorder=4
                    )
                
                # Cases normales
                else:
                    normal_rect = patches.Rectangle(
                        (j + 0.1, i + 0.1), 0.8, 0.8,
                        color='lightgray', alpha=0.3, zorder=1
                    )
                    self.ax.add_patch(normal_rect)
        
        # Ajouter des informations
        info_text = f"Position: {self.current_pos} | Steps: {self.steps}"
        if self.last_action is not None:
            action_names = {0: '↑', 1: '→', 2: '↓', 3: '←'}
            info_text += f" | Dernière action: {action_names[self.last_action]}"
        
        self.ax.set_title(info_text, fontsize=12, pad=20)
        
        # Afficher la flèche de la dernière action
        if self.last_action is not None and self.render_mode == 'human':
            arrow_color = 'orange'
            
            start_x = self.current_pos[1] + 0.5
            start_y = self.current_pos[0] + 0.5
            
            # Utiliser une approche différente pour les flèches
            dx, dy = 0, 0
            if self.last_action == 0:  # Haut
                dx, dy = 0, -0.3
            elif self.last_action == 1:  # Droite
                dx, dy = 0.3, 0
            elif self.last_action == 2:  # Bas
                dx, dy = 0, 0.3
            elif self.last_action == 3:  # Gauche
                dx, dy = -0.3, 0
            
            # Utiliser plt.arrow au lieu de FancyArrowPatch
            self.ax.arrow(start_x, start_y, dx, dy,
                         head_width=0.15, head_length=0.15,
                         fc=arrow_color, ec=arrow_color,
                         alpha=0.8, zorder=10)
        
        # Mettre à jour l'affichage
        plt.tight_layout()
        if self.render_mode == 'human':
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.01)  # Pause courte pour l'animation
        
        if self.render_mode == 'rgb_array':
            self.fig.canvas.draw()
            rgba = np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8)
            rgba = rgba.reshape(self.fig.canvas.get_width_height()[::-1] + (4,))
            return rgba[:, :, :3]  # Retourne RGB sans canal alpha
    
    def close(self):
        """Ferme l'environnement et les fenêtres de rendu"""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
    
    def get_state_value_grid(self, agent=None) -> np.ndarray:
        """
        Calcule la grille des valeurs d'état
        
        Args:
            agent: Agent pour calculer les valeurs (si None, valeurs basiques)
            
        Returns:
            Grille des valeurs d'état
        """
        rows, cols = self.grid_size
        value_grid = np.zeros((rows, cols))
        
        for i in range(rows):
            for j in range(cols):
                pos = (i, j)
                
                # Valeur du but
                if pos == self.goal_pos:
                    value_grid[i, j] = self.goal_reward
                
                # Valeur des obstacles
                elif pos in self.obstacles:
                    value_grid[i, j] = self.obstacle_penalty
                
                # Autres cases: valeur basée sur la distance au but
                else:
                    distance = self._calculate_distance(pos, self.goal_pos)
                    value_grid[i, j] = -distance * 0.1
        
        return value_grid
    
    def visualize_value_state(self, value_state: np.ndarray, title: str = "Value State"):
        """
        Visualise l'état de valeur dans la grille avec matplotlib
        
        Args:
            value_state: Tableau 2D des valeurs d'état
            title: Titre du graphique
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        rows, cols = self.grid_size
        
        # Créer une colormap
        cmap = plt.cm.RdYlGn
        
        # Normaliser les valeurs
        vmin = np.min(value_state)
        vmax = np.max(value_state)
        
        # Afficher les valeurs
        im = ax.imshow(value_state, cmap=cmap, vmin=vmin, vmax=vmax, 
                       extent=[0, cols, rows, 0])
        
        # Ajouter les valeurs textuelles
        for i in range(rows):
            for j in range(cols):
                # Couleur du texte basée sur la couleur de fond
                cell_value = value_state[i, j]
                text_color = 'white' if cell_value < (vmin + vmax) / 2 else 'black'
                
                # Afficher la valeur
                ax.text(j + 0.5, i + 0.5, f'{cell_value:.2f}', 
                       ha='center', va='center', 
                       color=text_color, fontweight='bold')
        
        # Ajouter la grille et les éléments spéciaux
        for i in range(rows):
            for j in range(cols):
                pos = (i, j)
                if pos == self.goal_pos:
                    rect = plt.Rectangle((j, i), 1, 1, 
                                       fill=False, edgecolor='green', 
                                       linewidth=3)
                    ax.add_patch(rect)
                    ax.text(j + 0.5, i + 0.5, 'GOAL', 
                           ha='center', va='center', 
                           color='darkgreen', fontweight='bold', fontsize=10)
                elif pos in self.obstacles:
                    rect = plt.Rectangle((j, i), 1, 1, 
                                       fill=False, edgecolor='red', 
                                       linewidth=3)
                    ax.add_patch(rect)
                    ax.text(j + 0.5, i + 0.5, 'OBST', 
                           ha='center', va='center', 
                           color='darkred', fontweight='bold', fontsize=10)
                elif pos == self.start_pos:
                    rect = plt.Rectangle((j, i), 1, 1, 
                                       fill=False, edgecolor='blue', 
                                       linewidth=2, linestyle='--')
                    ax.add_patch(rect)
        
        # Configuration du graphique
        ax.set_xticks(np.arange(cols))
        ax.set_yticks(np.arange(rows))
        ax.set_xticklabels(np.arange(cols))
        ax.set_yticklabels(np.arange(rows))
        ax.grid(color='black', linestyle='-', linewidth=1, alpha=0.3)
        
        # Barre de couleur
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Valeur de l\'état', fontsize=12)
        
        ax.set_title(title, fontsize=14, pad=20)
        plt.tight_layout()
        plt.show()