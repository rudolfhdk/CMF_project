"""
This module includes plotting functions.
"""
import matplotlib.pyplot as plt
import numpy as np


def plot_velocity_heatmap(r, z, velocity, title="Velocity Heatmap", cmap="turbo", **kwargs):
    """
    Create a heatmap of velocity component in r-z plane.
    
    Args:
        r: 1D array of radial grid points
        z: 1D array of axial grid points
        velocity_component: 2D array of velocity values (r × z)
        title: Title for the plot
        cmap: Colormap to use (default: 'viridis')
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.contourf(r, z, velocity, levels=20, cmap=cmap, **kwargs)
    
    ax.set_xlabel("r")
    ax.set_ylabel("z")
    ax.set_title(title)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Velocity")

    return fig, ax