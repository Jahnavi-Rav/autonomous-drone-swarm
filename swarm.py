"""Autonomous Drone Swarm - Decentralized swarm intelligence"""
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class Drone:
    id: int
    position: np.ndarray
    velocity: np.ndarray
    target: np.ndarray = None
    
    def update(self, neighbors: List['Drone'], dt=0.1):
        """Boids algorithm for swarm behavior"""
        if len(neighbors) == 0:
            return
        
        # Cohesion
        center = np.mean([d.position for d in neighbors], axis=0)
        cohesion = (center - self.position) * 0.01
        
        # Separation
        separation = np.zeros(3)
        for d in neighbors:
            diff = self.position - d.position
            dist = np.linalg.norm(diff)
            if dist < 5.0 and dist > 0:
                separation += diff / dist
        
        # Alignment
        avg_velocity = np.mean([d.velocity for d in neighbors], axis=0)
        alignment = (avg_velocity - self.velocity) * 0.05
        
        # Update
        self.velocity += cohesion + separation * 0.5 + alignment
        self.velocity = np.clip(self.velocity, -2, 2)
        self.position += self.velocity * dt


class SwarmController:
    def __init__(self, n_drones=10):
        self.drones = [
            Drone(i, np.random.randn(3)*10, np.random.randn(3)*0.5)
            for i in range(n_drones)
        ]
    
    def step(self):
        for drone in self.drones:
            neighbors = [d for d in self.drones if d.id != drone.id]
            drone.update(neighbors)


if __name__ == "__main__":
    swarm = SwarmController(n_drones=20)
    for _ in range(100):
        swarm.step()
    print(f"Swarm of {len(swarm.drones)} drones running")
