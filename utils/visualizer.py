"""
Module de visualisation pour GridWorld RL
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap


class GridVisualizer:
    """Classe pour visualiser différents aspects de GridWorld"""
    
    def __init__(self, env):
        """Initialise le visualiseur"""
        self.env = env
        self.fig = None
        self.ax = None
        
    def create_figure(self, title="GridWorld", figsize=(10, 8)):
        """Crée une nouvelle figure"""
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.set_title(title, fontsize=14, pad=20)
        return self.fig, self.ax
    
    def draw_base_grid(self):
        """Dessine la grille de base"""
        rows, cols = self.env.grid_size
        
        # Effacer l'axe
        self.ax.clear()
        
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
        
        # Dessiner les éléments fixes
        for i in range(rows):
            for j in range(cols):
                cell_pos = (i, j)
                
                # But
                if cell_pos == self.env.goal_pos:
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
                elif cell_pos in self.env.obstacles:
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
                
                # Position de départ
                elif cell_pos == self.env.start_pos:
                    start_circle = patches.Circle(
                        (j + 0.5, i + 0.5), 0.2,
                        color='blue', alpha=0.5, zorder=2
                    )
                    self.ax.add_patch(start_circle)
    
    def visualize_value_function(self, value_function, title="Fonction de Valeur"):
        """
        Visualise une fonction de valeur
        
        Args:
            value_function: Tableau 2D des valeurs d'état
            title: Titre du graphique
        """
        self.create_figure(title)
        rows, cols = self.env.grid_size
        
        # Créer une colormap
        cmap = plt.cm.RdYlGn
        
        # Normaliser les valeurs
        vmin = np.min(value_function)
        vmax = np.max(value_function)
        
        # Afficher les valeurs comme une image de chaleur
        im = self.ax.imshow(value_function, cmap=cmap, 
                           vmin=vmin, vmax=vmax, 
                           extent=[0, cols, rows, 0],
                           alpha=0.6)
        
        # Dessiner la grille de base
        self.draw_base_grid()
        
        # Ajouter les valeurs textuelles
        for i in range(rows):
            for j in range(cols):
                cell_value = value_function[i, j]
                
                # Couleur du texte basée sur la couleur de fond
                text_color = 'white' if cell_value < (vmin + vmax) / 2 else 'black'
                
                # Afficher la valeur (sauf pour les obstacles)
                if (i, j) not in self.env.obstacles and (i, j) != self.env.goal_pos:
                    self.ax.text(j + 0.5, i + 0.5, f'{cell_value:.2f}',
                               ha='center', va='center',
                               color=text_color, fontweight='bold')
        
        # Ajouter une barre de couleur
        cbar = self.fig.colorbar(im, ax=self.ax, fraction=0.046, pad=0.04)
        cbar.set_label('Valeur de l\'état', fontsize=12)
        
        plt.tight_layout()
        return self.fig
    
    def visualize_policy(self, policy, title="Politique"):
        """
        Visualise une politique
        
        Args:
            policy: Tableau 2D des actions optimales
            title: Titre du graphique
        """
        self.create_figure(title)
        rows, cols = self.env.grid_size
        
        # Symboles pour les actions
        action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
        
        # Dessiner la grille de base
        self.draw_base_grid()
        
        # Ajouter les actions
        for i in range(rows):
            for j in range(cols):
                cell_pos = (i, j)
                
                # Sauter le but et les obstacles
                if cell_pos == self.env.goal_pos or cell_pos in self.env.obstacles:
                    continue
                
                # Ajouter la flèche d'action
                action = policy[i, j]
                arrow_color = 'blue'
                arrow_alpha = 0.7
                
                # Position de départ de la flèche
                start_x = j + 0.5
                start_y = i + 0.5
                
                # Direction de la flèche
                if action == 0:  # Haut
                    dx, dy = 0, -0.3
                elif action == 1:  # Droite
                    dx, dy = 0.3, 0
                elif action == 2:  # Bas
                    dx, dy = 0, 0.3
                elif action == 3:  # Gauche
                    dx, dy = -0.3, 0
                else:
                    dx, dy = 0, 0
                
                # Dessiner la flèche
                self.ax.arrow(start_x, start_y, dx, dy,
                            head_width=0.15, head_length=0.15,
                            fc=arrow_color, ec=arrow_color,
                            alpha=arrow_alpha, zorder=5)
                
                # Ajouter le symbole de l'action
                self.ax.text(start_x, start_y, action_symbols[action],
                           ha='center', va='center',
                           color='darkblue', fontsize=16, fontweight='bold',
                           zorder=6)
        
        plt.tight_layout()
        return self.fig
    
    def visualize_q_values(self, q_table, title="Valeurs Q"):
        """
        Visualise les valeurs Q pour un état
        
        Args:
            q_table: Tableau 3D des valeurs Q
            title: Titre du graphique
        """
        rows, cols = self.env.grid_size
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
        fig.suptitle(title, fontsize=16)
        
        for i in range(rows):
            for j in range(cols):
                ax = axes[i, j] if rows > 1 and cols > 1 else axes
                
                # Préparer les données
                q_values = q_table[i, j]
                actions = ['Haut', 'Droite', 'Bas', 'Gauche']
                
                # Créer un diagramme à barres
                bars = ax.bar(actions, q_values, color=['red', 'green', 'blue', 'orange'])
                
                # Colorer la meilleure action
                best_action = np.argmax(q_values)
                bars[best_action].set_color('gold')
                bars[best_action].set_edgecolor('black')
                bars[best_action].set_linewidth(2)
                
                # Configuration de l'axe
                ax.set_title(f'({i},{j})', fontsize=10)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3, axis='y')
                
                # Ajouter les valeurs sur les barres
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        return fig
    
    def visualize_state_visitation(self, visitation_counts, title="Visites des États"):
        """
        Visualise le nombre de visites par état
        
        Args:
            visitation_counts: Tableau 2D des comptes de visite
            title: Titre du graphique
        """
        self.create_figure(title)
        rows, cols = self.env.grid_size
        
        # Normaliser les comptes
        if np.max(visitation_counts) > 0:
            normalized_counts = visitation_counts / np.max(visitation_counts)
        else:
            normalized_counts = visitation_counts
        
        # Créer une colormap pour les visites
        cmap = plt.cm.Blues
        
        # Afficher les visites
        im = self.ax.imshow(normalized_counts, cmap=cmap, 
                           extent=[0, cols, rows, 0],
                           alpha=0.6, vmin=0, vmax=1)
        
        # Dessiner la grille de base
        self.draw_base_grid()
        
        # Ajouter les comptes textuels
        for i in range(rows):
            for j in range(cols):
                count = visitation_counts[i, j]
                if count > 0:
                    self.ax.text(j + 0.5, i + 0.5, str(count),
                               ha='center', va='center',
                               color='white' if normalized_counts[i, j] > 0.5 else 'black',
                               fontweight='bold')
        
        # Ajouter une barre de couleur
        cbar = self.fig.colorbar(im, ax=self.ax, fraction=0.046, pad=0.04)
        cbar.set_label('Fréquence de visite (normalisée)', fontsize=12)
        
        plt.tight_layout()
        return self.fig
    
    def show(self):
        """Affiche la figure"""
        if self.fig:
            plt.show()
    
    def save(self, filename):
        """Sauvegarde la figure"""
        if self.fig:
            self.fig.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"📸 Figure sauvegardée: {filename}")