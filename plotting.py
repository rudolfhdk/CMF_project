"""
This module includes plotting functions.
"""
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def plot_velocity_heatmap(r, z, velocity, title="Velocity Heatmap", cmap="turbo"):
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
    im = ax.contourf(r, z, velocity, levels=20, cmap=cmap)
    
    ax.set_xlabel("r")
    ax.set_ylabel("z")
    ax.set_title(title)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Velocity")

    return fig, ax

def _plot_cylinder(ax, radius, length, alpha=0.2, color='gray'):
    """
    Plot a transparent cylinder in 3D space.
    
    Args:
        ax: Matplotlib 3D axes object
        radius: Radius of the cylinder
        length: Height of the cylinder (along z-axis)
        alpha: Transparency level (0-1, default: 0.2)
        color: Color of the cylinder (default: 'gray')
    """
    # Create cylinder surface
    theta = np.linspace(0, 2 * np.pi, 50)
    z_cyl = np.linspace(0, length, 50)
    Theta, Z = np.meshgrid(theta, z_cyl)
    
    X = radius * np.cos(Theta)
    Y = radius * np.sin(Theta)
    
    # Plot the cylinder surface
    ax.plot_surface(X, Y, Z, alpha=alpha, color=color, edgecolor='none')

def animate(
        positions_memory, number_of_particles, radius, length, iterations, 
        shadows = False, interval=300, fps=30, save_as="result"
        ):
    """
    Creates an animation of moving particles in an n-dimensional box with unique colors and shadows in 3D.
    """
    colors = plt.cm.jet(np.linspace(0, 1, number_of_particles))  # Assign a unique color to each particle

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(0, length)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=20, azim=20,)  # Rotate the plot 180 degrees around the Z-axis

    _plot_cylinder(ax, radius, length, alpha=0.15, color='gray')

    points = [ax.plot([], [], [], 'o', color=colors[i])[0] for i in range(number_of_particles)]
    
    if shadows:
        # Shadow projections
        shadow_x = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_y = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_z = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        
        # Dashed lines connecting particles to shadows, change alpha back to 0.5 to enable
        shadow_lines = [ax.plot([], [], [], '--', color=colors[i], alpha=0.0)[0] for i in range(number_of_particles)]

    def update(frame):
        for i in range(number_of_particles):
            x, y, z = positions_memory[:, i, frame]
            points[i].set_data([x], [y])
            points[i].set_3d_properties([z])
            
            if shadows:
                # Update shadows
                # Shadow on x-z plane (y = -radius)
                shadow_x[i].set_data([x], [-radius])
                shadow_x[i].set_3d_properties([z])
                
                # Shadow on y-z plane (x = radius)
                shadow_y[i].set_data([radius], [y])
                shadow_y[i].set_3d_properties([z])
                
                # Shadow on x-y plane (z = 0)
                shadow_z[i].set_data([x], [y])
                shadow_z[i].set_3d_properties([0])
                
                # # Update dashed lines
                # shadow_lines[i].set_data([x, x], [y, y])
                # shadow_lines[i].set_3d_properties([z, lower_bound])
            
                
        if shadows: return points + shadow_x + shadow_y + shadow_z + shadow_lines
        
        return points

    ani = animation.FuncAnimation(fig, update, frames=iterations, interval=interval, blit=True)

    # Save as mp4
    FFwriter = animation.FFMpegWriter(fps=fps)
    ani.save(f"{save_as}.mp4", writer=FFwriter)
    plt.show()
    plt.close()

def animate2(
        positions_memory, number_of_particles, radius, length, iterations, 
        shadows=False, interval=300, fps=30, save_as="result",
        figsize=(4, 8)
        ):
    """
    Creates an animation of moving particles in an n-dimensional box with unique colors and shadows in 3D.
    """
    colors = plt.cm.jet(np.linspace(0, 1, number_of_particles))

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    size = 1.5
    center = 0.5

    ax.set_position([center - size / 2, center - size / 2, size, size])

    # Adjust how tightly the 3D box is packed inside the axes area.
    # pb_aspect controls the x:y:z ratio of the box itself.
    ax.set_box_aspect([1, 1, figsize[1] / figsize[0]])  # match your cylinder proportions

    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(0, length)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=20, azim=20)

    _plot_cylinder(ax, radius, length, alpha=0.15, color='gray')

    points = [ax.plot([], [], [], 'o', color=colors[i])[0] for i in range(number_of_particles)]

    if shadows:
        shadow_x = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_y = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_z = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_lines = [ax.plot([], [], [], '--', color=colors[i], alpha=0.0)[0] for i in range(number_of_particles)]

    def update(frame):
        for i in range(number_of_particles):
            x, y, z = positions_memory[:, i, frame]
            points[i].set_data([x], [y])
            points[i].set_3d_properties([z])

            if shadows:
                shadow_x[i].set_data([x], [-radius])
                shadow_x[i].set_3d_properties([z])

                shadow_y[i].set_data([radius], [y])
                shadow_y[i].set_3d_properties([z])

                shadow_z[i].set_data([x], [y])
                shadow_z[i].set_3d_properties([0])

        if shadows:
            return points + shadow_x + shadow_y + shadow_z + shadow_lines
        return points

    ani = animation.FuncAnimation(fig, update, frames=iterations, interval=interval, blit=True)

    FFwriter = animation.FFMpegWriter(fps=fps)
    ani.save(f"{save_as}.mp4", writer=FFwriter)
    plt.show()
    plt.close()