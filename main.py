#!/usr/bin/env python3
"""
Script principal pour GridWorld Reinforcement Learning
Auteur: Votre Nom
Date: $(date +%Y-%m-%d)
"""

import numpy as np
import matplotlib.pyplot as plt
from environment.gridworld_env import GridWorldEnv
from agents.base_agent import RandomAgent, ValueIterationAgent
import time
import argparse


def parse_arguments():
    """Parse les arguments de ligne de commande"""
    parser = argparse.ArgumentParser(description='GridWorld RL Environment')
    parser.add_argument('--mode', type=str, default='demo',
                       choices=['demo', 'random', 'value', 'train'],
                       help='Mode d\'exécution')
    parser.add_argument('--grid-size', type=int, nargs=2, default=[6, 6],
                       help='Taille de la grille (lignes colonnes)')
    parser.add_argument('--episodes', type=int, default=3,
                       help='Nombre d\'épisodes')
    parser.add_argument('--render', action='store_true',
                       help='Activer le rendu visuel')
    return parser.parse_args()


def print_banner():
    """Affiche une bannière stylisée"""
    banner = """
    ╔══════════════════════════════════════════════════════╗
    ║      GridWorld Reinforcement Learning Project        ║
    ║      Environnement Gymnasium avec Matplotlib         ║
    ╚══════════════════════════════════════════════════════╝
    """
    print(banner)


def create_custom_environment(args):
    """Crée un environnement personnalisé"""
    print("Création de l'environnement GridWorld...")
    print(f"  Taille de grille: {args.grid_size[0]}x{args.grid_size[1]}")
    
    render_mode = 'human' if args.render else None
    
    env = GridWorldEnv(
        grid_size=tuple(args.grid_size),
        start_pos=(0, 0),
        goal_pos=(args.grid_size[0]-1, args.grid_size[1]-1),
        obstacles=[(1, 1), (2, 3), (3, 2), (4, 4)],
        step_penalty=-0.1,
        goal_reward=1.0,
        obstacle_penalty=-1.0,
        max_steps=100,
        render_mode=render_mode
    )
    
    print("Environnement créé avec succès!")
    return env


def run_random_agent_demo(env, num_episodes=3):
    """Exécute une démo avec agent aléatoire"""
    print("\n" + "="*60)
    print("DÉMONSTRATION: Agent Aléatoire")
    print("="*60)
    
    agent = RandomAgent(env.action_space, env.grid_size)
    
    for episode in range(num_episodes):
        print(f"\n🎮 Épisode {episode + 1}/{num_episodes}")
        print("-" * 40)
        
        obs, info = env.reset()
        total_reward = 0
        steps = 0
        
        while True:
            # Choisir une action
            action = agent.choose_action(obs)
            
            # Exécuter l'action
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            # Mettre à jour
            obs = next_obs
            total_reward += reward
            steps += 1
            
            # Afficher les informations
            action_names = {0: '↑ HAUT', 1: '→ DROITE', 2: '↓ BAS', 3: '← GAUCHE'}
            action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
            
            print(f"   Step {steps}: {action_symbols[action]} "
                  f"| Reward: {reward:6.2f} | Position: {obs}")
            
            # Vérifier la fin de l'épisode
            if terminated:
                print(f"   But atteint! En {steps} steps")
                break
            elif truncated:
                print(f"   Timeout après {steps} steps")
                break
            
            # Pause pour visualisation
            if env.render_mode == 'human':
                time.sleep(0.3)
        
        print(f"   Récompense totale: {total_reward:.2f}")
        agent.total_rewards.append(total_reward)
        agent.episode_lengths.append(steps)
        
        # Pause entre les épisodes
        if episode < num_episodes - 1:
            time.sleep(1)
    
    # Afficher les statistiques
    print("\n Statistiques de l'agent aléatoire:")
    print(f"  Récompense moyenne: {np.mean(agent.total_rewards):.2f}")
    print(f"  Longueur moyenne: {np.mean(agent.episode_lengths):.1f} steps")
    
    return agent


def run_value_iteration_demo():
    """Démo avec itération de valeur"""
    print("\n" + "="*60)
    print("DÉMONSTRATION: Itération de Valeur")
    print("="*60)
    
    # Créer l'environnement sans rendu pour l'entraînement
    env = GridWorldEnv(
        grid_size=(5, 5),
        start_pos=(0, 0),
        goal_pos=(4, 4),
        obstacles=[(1, 1), (2, 2), (3, 3)],
        render_mode=None
    )
    
    # Créer et entraîner l'agent
    print("Entraînement de l'agent Value Iteration...")
    agent = ValueIterationAgent(
        action_space=env.action_space,
        state_shape=env.grid_size,
        goal_pos=env.goal_pos,
        obstacles=env.obstacles,
        gamma=0.9,
        theta=1e-4
    )
    
    agent.value_iteration(env, max_iterations=500)
    
    # Afficher les résultats
    print("\n Résultats de l'itération de valeur:")
    print("\nFonction de valeur optimale:")
    print(np.round(agent.V, 2))
    
    print("\n Politique optimale:")
    policy_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
    for i in range(env.grid_size[0]):
        row_str = ""
        for j in range(env.grid_size[1]):
            if (i, j) == env.goal_pos:
                row_str += "  "
            elif (i, j) in env.obstacles:
                row_str += "  "
            elif (i, j) == env.start_pos:
                row_str += f" {policy_symbols[agent.policy[i, j]]}"
            else:
                row_str += f" {policy_symbols[agent.policy[i, j]]} "
        print(row_str)
    
     # Tester la politique
    print("\n Test de la politique apprise:")
    env.render_mode = 'human'
    obs, info = env.reset()
    total_reward = 0
    steps = 0
    
    while steps < 50:
        action = agent.choose_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
        print(f"  Step {steps}: {action_symbols[action]} | "
              f"Reward: {reward:6.2f} | Position: {obs}")
        
        if terminated or truncated:
            print(f"  Épisode terminé après {steps} steps")
            break
        
        time.sleep(0.5)
    
    print(f"   Récompense totale: {total_reward:.2f}")
    
    # Visualiser la convergence
    print("\n Visualisation de la convergence...")
    agent.plot_convergence()
    
    # Visualiser la fonction de valeur
    env.visualize_value_state(agent.V, "Fonction de Valeur Optimale")
    
    env.close()
    return agent


def visualize_value_state_demo():
    """Démo de visualisation des états de valeur"""
    print("\n" + "="*60)
    print("DÉMONSTRATION: Visualisation des États de Valeur")
    print("="*60)
    
    # Créer plusieurs environnements pour démontrer différents scénarios
    scenarios = [
        {
            'name': 'Petite grille simple',
            'grid_size': (4, 4),
            'obstacles': [(1, 1), (2, 2)],
            'goal_pos': (3, 3)
        },
        {
            'name': 'Grille avec obstacles complexes',
            'grid_size': (6, 6),
            'obstacles': [(1, 2), (2, 1), (2, 3), (3, 2), (4, 4)],
            'goal_pos': (5, 5)
        },
        {
            'name': 'Grande grille avec chemin sinueux',
            'grid_size': (8, 8),
            'obstacles': [(i, 3) for i in range(1, 7)] + [(3, i) for i in range(1, 7)],
            'goal_pos': (7, 7)
        }
    ]
    
    for i, scenario in enumerate(scenarios):
        print(f"\n Scénario {i+1}: {scenario['name']}")
        
        env = GridWorldEnv(
            grid_size=scenario['grid_size'],
            start_pos=(0, 0),
            goal_pos=scenario['goal_pos'],
            obstacles=scenario['obstacles'],
            render_mode=None
        )
        
        # Créer un agent Value Iteration pour ce scénario
        agent = ValueIterationAgent(
            action_space=env.action_space,
            state_shape=env.grid_size,
            goal_pos=env.goal_pos,
            obstacles=env.obstacles,
            gamma=0.9,
            theta=1e-4
        )
        
        # Entraîner rapidement
        print("  Entraînement en cours...")
        agent.value_iteration(env, max_iterations=200)
        
        # Visualiser la fonction de valeur
        env.visualize_value_state(
            agent.V, 
            f"Fonction de Valeur - {scenario['name']}"
        )
        
        env.close()


def interactive_demo():
    """Démo interactive pour explorer l'environnement"""
    print("\n" + "="*60)
    print("DÉMONSTRATION INTERACTIVE")
    print("="*60)
    
    print("\n Contrôles:")
    print("  ↑ : Action 0 (Haut)")
    print("  → : Action 1 (Droite)")
    print("  ↓ : Action 2 (Bas)")
    print("  ← : Action 3 (Gauche)")
    print("  q : Quitter")
    print("  r : Réinitialiser")
    print("  v : Afficher la grille de valeur")
    
    env = GridWorldEnv(
        grid_size=(6, 6),
        start_pos=(0, 0),
        goal_pos=(5, 5),
        obstacles=[(1, 1), (2, 3), (3, 2), (4, 4)],
        render_mode='human',
        max_steps=50
    )
    
    obs, info = env.reset()
    total_reward = 0
    steps = 0
    
    print("\n Environnement prêt! Utilisez les touches pour contrôler l'agent.")
    
    # En mode interactif simple (pour terminal)
    while True:
        print(f"\n État actuel:")
        print(f"  Position: {obs}")
        print(f"  Steps: {steps}")
        print(f"  Récompense totale: {total_reward:.2f}")
        print(f"  Distance au but: {info['distance_to_goal']}")
        
        action_input = input("\nEntrez l'action (0-3, q=quitter, r=reset, v=valeur): ").strip().lower()
        
        if action_input == 'q':
            print(" Fin de la démo interactive.")
            break
        elif action_input == 'r':
            print(" Réinitialisation...")
            obs, info = env.reset()
            total_reward = 0
            steps = 0
            continue
        elif action_input == 'v':
            print(" Calcul de la grille de valeur...")
            value_grid = env.get_state_value_grid()
            env.visualize_value_state(value_grid, "Grille de Valeur Basique")
            continue
        
        try:
            action = int(action_input)
            if action not in [0, 1, 2, 3]:
                print(" Action invalide! Entrez 0-3, q, r ou v")
                continue
        except ValueError:
            print(" Entrée invalide! Entrez 0-3, q, r ou v")
            continue
        
        # Exécuter l'action
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        action_names = {0: '↑ HAUT', 1: '→ DROITE', 2: '↓ BAS', 3: '← GAUCHE'}
        print(f"\n  Action: {action_names[action]}")
        print(f"  Récompense: {reward:.2f}")
        print(f"  Nouvelle position: {obs}")
        
        if terminated:
            if obs == env.goal_pos:
                print(" FÉLICITATIONS! Vous avez atteint le but!")
            else:
                print(" Vous avez touché un obstacle!")
            print(f"Score final: {total_reward:.2f}")
            break
        elif truncated:
            print(" Temps écoulé! Épisode terminé.")
            break
    
    env.close()


def main():
    """Fonction principale"""
    args = parse_arguments()
    print_banner()
    
    print(" Paramètres d'exécution:")
    print(f"  Mode: {args.mode}")
    print(f"  Taille grille: {args.grid_size[0]}x{args.grid_size[1]}")
    print(f"  Nombre d'épisodes: {args.episodes}")
    print(f"  Rendu visuel: {'Activé' if args.render else 'Désactivé'}")
    
    try:
        if args.mode == 'demo':
            print("\n Lancement de la démo complète...")
            # 1. Agent aléatoire
            env = create_custom_environment(args)
            random_agent = run_random_agent_demo(env, args.episodes)
            env.close()
            
            # 2. Value Iteration
            value_agent = run_value_iteration_demo()
            
            # 3. Visualisation des états de valeur
            visualize_value_state_demo()
            
            print("\n" + "="*60)
            print(" DÉMO TERMINÉE AVEC SUCCÈS!")
            print("="*60)
            
        elif args.mode == 'random':
            print("\n Mode: Agent Aléatoire")
            env = create_custom_environment(args)
            agent = run_random_agent_demo(env, args.episodes)
            
            # Afficher les performances
            agent.plot_performance()
            env.close()
            
        elif args.mode == 'value':
            print("\n Mode: Itération de Valeur")
            agent = run_value_iteration_demo()
            
        elif args.mode == 'train':
            print("\n Mode: Entraînement")
            print("Cette fonctionnalité sera implémentée dans train.py")
            # Vous pourriez ajouter Q-Learning ici
        
        else:
            print(f"\n Mode inconnu: {args.mode}")
            print("Utilisez --help pour voir les options disponibles")
    
    except KeyboardInterrupt:
        print("\n\n  Programme interrompu par l'utilisateur.")
    except Exception as e:
        print(f"\n Une erreur s'est produite: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()