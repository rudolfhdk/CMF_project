"""
This module includes plotting functions.
"""
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from tqdm import tqdm


def plot_velocity_heatmap(r, z, velocity, title=None, cmap="turbo", xlabel = "$r$ [m]", ylabel = "z [m]", cbarlabel = "$v$ [m/s]", figsize = (6,10)):
    """
    Create a heatmap of velocity component in r-z plane.
    
    Args:
        r: 1D array of radial grid points
        z: 1D array of axial grid points
        velocity_component: 2D array of velocity values (r × z)
        title: Title for the plot
        cmap: Colormap to use (default: 'viridis')
    """
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.contourf(r, z, velocity, levels=20, cmap=cmap)
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(cbarlabel)

    plt.tight_layout()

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

def animate2(
        positions_memory, number_of_particles, radius, length, iterations, 
        shadows=False, interval=None, fps=30, save_as="result",
        figsize=(4, 8), elev=20, azim = 20
        ):
    """
    Creates an animation of moving particles in an n-dimensional box with unique colors and shadows in 3D.
    """
    if interval == None:
        interval = 1000 // fps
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
    ax.view_init(elev=elev, azim=azim)

    _plot_cylinder(ax, radius, length, alpha=0.15, color='gray')

    points = [ax.plot([], [], [], 'o', color=colors[i])[0] for i in range(number_of_particles)]

    if shadows:
        shadow_x = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_y = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_z = [ax.plot([], [], '.', color=colors[i], alpha=0.3)[0] for i in range(number_of_particles)]
        shadow_lines = [ax.plot([], [], [], '--', color=colors[i], alpha=0.0)[0] for i in range(number_of_particles)]

    def update(frame):
        for i in (range(number_of_particles)):
            x, y, z = positions_memory[frame, i,:]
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
    

def animate3(
        positions_memory, number_of_particles, radius, length, iterations,
        shadows=False, interval=None, fps=30, save_as="result",
        figsize=(4, 8), elev=20, azim=20, dpi=72
        ):
    """
    Optimized animation of moving particles in a 3D cylinder.
    """
    if interval is None:
        interval = 1000 // fps

    colors = plt.cm.jet(np.linspace(0, 1, number_of_particles))

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')

    size = 1.5
    center = 0.5
    ax.set_position([center - size / 2, center - size / 2, size, size])
    ax.set_box_aspect([1, 1, figsize[1] / figsize[0]])
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(0, length)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=elev, azim=azim)

    _plot_cylinder(ax, radius, length, alpha=0.15, color='gray')

    # Pre-slice positions for all frames — avoids repeated indexing in update()
    # Shape: (iterations, number_of_particles, 3)
    all_positions = positions_memory[:iterations]

    # Use scatter instead of individual plot objects — one artist per frame update
    frame0 = all_positions[0]
    scatter = ax.scatter(
        frame0[:, 0], frame0[:, 1], frame0[:, 2],
        c=colors, s=20, depthshade=True
    )

    shadow_artists = []
    if shadows:
        sx = ax.scatter(frame0[:, 0], np.full(number_of_particles, -radius), frame0[:, 2],
                        c=colors, s=10, alpha=0.3, depthshade=False)
        sy = ax.scatter(np.full(number_of_particles, radius), frame0[:, 1], frame0[:, 2],
                        c=colors, s=10, alpha=0.3, depthshade=False)
        sz = ax.scatter(frame0[:, 0], frame0[:, 1], np.zeros(number_of_particles),
                        c=colors, s=10, alpha=0.3, depthshade=False)
        shadow_artists = [sx, sy, sz]

    def update(frame):
        pos = all_positions[frame]           # shape (N, 3), one slice, no per-particle loop
        scatter._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])

        if shadows:
            shadow_artists[0]._offsets3d = (pos[:, 0], np.full(number_of_particles, -radius), pos[:, 2])
            shadow_artists[1]._offsets3d = (np.full(number_of_particles, radius), pos[:, 1], pos[:, 2])
            shadow_artists[2]._offsets3d = (pos[:, 0], pos[:, 1], np.zeros(number_of_particles))

        return [scatter] + shadow_artists

    ani = animation.FuncAnimation(
        fig, update, frames=iterations,
        interval=interval,
        blit=False,           # blit=True is broken for 3D axes
        cache_frame_data=False
    )

    writer = animation.FFMpegWriter(fps=fps, extra_args=['-vcodec', 'libx264', '-crf', '23'])
    ani.save(f"{save_as}.mp4", writer=writer, dpi=dpi)
    plt.show()
    plt.close()

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def animate4(
        positions_memory, number_of_particles, radius, length, iterations,
        shadows=False, interval=None, fps=30, save_as="result",
        figsize=(4, 8), elev=20, azim=20, dpi=72
        ):
    """
    Optimized animation using manual frame writing — bypasses FuncAnimation
    entirely for maximum throughput.
    """
    colors = plt.cm.jet(np.linspace(0, 1, number_of_particles))

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')

    size = 1.5
    center = 0.5
    ax.set_position([center - size / 2, center - size / 2, size, size])
    ax.set_box_aspect([1, 1, figsize[1] / figsize[0]])
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(0, length)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=elev, azim=azim)

    _plot_cylinder(ax, radius, length, alpha=0.15, color='gray')

    # Pre-slice all frames upfront — one contiguous array read
    all_positions = positions_memory[:iterations]  # (iterations, N, 3)

    # Initialise scatter with frame 0
    frame0 = all_positions[0]
    scatter = ax.scatter(
        frame0[:, 0], frame0[:, 1], frame0[:, 2],
        c=colors, s=20, depthshade=True
    )

    shadow_artists = []
    if shadows:
        sx = ax.scatter(frame0[:, 0], np.full(number_of_particles, -radius), frame0[:, 2],
                        c=colors, s=10, alpha=0.3, depthshade=False)
        sy = ax.scatter(np.full(number_of_particles, radius), frame0[:, 1], frame0[:, 2],
                        c=colors, s=10, alpha=0.3, depthshade=False)
        sz = ax.scatter(frame0[:, 0], frame0[:, 1], np.zeros(number_of_particles),
                        c=colors, s=10, alpha=0.3, depthshade=False)
        shadow_artists = [sx, sy, sz]

    # Draw the static parts of the figure once before the loop
    fig.canvas.draw()

    writer = animation.FFMpegWriter(
        fps=fps,
        extra_args=['-vcodec', 'libx264', '-crf', '23']
    )

    with writer.saving(fig, f"{save_as}.mp4", dpi=dpi):
        for frame in range(iterations):
            pos = all_positions[frame]  # (N, 3)

            # Update particle positions
            scatter._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])

            if shadows:
                shadow_artists[0]._offsets3d = (pos[:, 0], np.full(number_of_particles, -radius), pos[:, 2])
                shadow_artists[1]._offsets3d = (np.full(number_of_particles, radius), pos[:, 1], pos[:, 2])
                shadow_artists[2]._offsets3d = (pos[:, 0], pos[:, 1], np.zeros(number_of_particles))

            # Redraw only the artists that changed, then grab the frame
            fig.canvas.draw()
            writer.grab_frame()

    plt.show()
    plt.close()

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def animate5(
        positions_memory, number_of_particles, radius, length, iterations,
        shadows=False, interval=None, fps=30, save_as="result",
        figsize=(4, 8), elev=20, azim=20, dpi=72,
        color_coord=None, cmap="jet", colorbar = False
        ):
    """
    Optimized animation using manual frame writing — bypasses FuncAnimation
    entirely for maximum throughput.

    Parameters
    ----------
    color_coord : int or None
        Coordinate axis to use for colouring particles (0=x, 1=y, 2=z).
        If None (default), particles are coloured by identity (fixed colours).
    cmap : str or Colormap
        Any matplotlib colormap name or object. Used only when color_coord
        is set. Defaults to "jet".
    """
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')

    size = 1.5
    center = 0.5
    ax.set_position([center - size / 2, center - size / 2, size, size])
    ax.set_box_aspect([1, 1, figsize[1] / figsize[0]])
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(0, length)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=elev, azim=azim)

    _plot_cylinder(ax, radius, length, alpha=0.10, color='gray')

    # Pre-slice all frames upfront — one contiguous array read
    all_positions = positions_memory[:iterations]  # (iterations, N, 3)
    frame0 = all_positions[0]

    # ── Colour setup ─────────────────────────────────────────────────────────
    if color_coord is not None:
        # Dynamic colouring: map coordinate value → colour each frame.
        # clim covers the full range across all frames so the scale is stable.
        coord_label = ["x", "y", "z"][color_coord]
        all_coord_values = all_positions[:, :, color_coord]  # (iterations, N)
        clim = (all_coord_values.min(), all_coord_values.max())

        init_c = frame0[:, color_coord]
        scatter_kwargs = dict(c=init_c, cmap=cmap, vmin=clim[0], vmax=clim[1],
                              s=20, depthshade=True)
        shadow_kwargs = dict(cmap=cmap, vmin=clim[0], vmax=clim[1],
                             s=10, alpha=0.3, depthshade=False)

        scatter = ax.scatter(frame0[:, 0], frame0[:, 1], frame0[:, 2],
                             **scatter_kwargs)
        if colorbar:
            fig.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1, label=coord_label)

        def update_colors(pos):
            vals = pos[:, color_coord]
            scatter.set_array(vals)
            if shadow_artists:
                for sa in shadow_artists:
                    sa.set_array(vals)

    else:
        # Fixed colouring: one colour per particle, never changes.
        fixed_colors = plt.cm.jet(np.linspace(0, 1, number_of_particles))
        scatter = ax.scatter(frame0[:, 0], frame0[:, 1], frame0[:, 2],
                             c=fixed_colors, s=20, depthshade=True)
        shadow_kwargs = dict(s=10, alpha=0.3, depthshade=False)

        def update_colors(pos):
            pass  # nothing to do

    # ── Shadow setup ─────────────────────────────────────────────────────────
    shadow_artists = []
    if shadows:
        if color_coord is not None:
            init_c = frame0[:, color_coord]
            sx = ax.scatter(frame0[:, 0], np.full(number_of_particles, -radius),
                            frame0[:, 2], c=init_c, **shadow_kwargs)
            sy = ax.scatter(np.full(number_of_particles, radius), frame0[:, 1],
                            frame0[:, 2], c=init_c, **shadow_kwargs)
            sz = ax.scatter(frame0[:, 0], frame0[:, 1],
                            np.zeros(number_of_particles), c=init_c, **shadow_kwargs)
        else:
            fixed_colors = plt.cm.jet(np.linspace(0, 1, number_of_particles))
            sx = ax.scatter(frame0[:, 0], np.full(number_of_particles, -radius),
                            frame0[:, 2], c=fixed_colors, **shadow_kwargs)
            sy = ax.scatter(np.full(number_of_particles, radius), frame0[:, 1],
                            frame0[:, 2], c=fixed_colors, **shadow_kwargs)
            sz = ax.scatter(frame0[:, 0], frame0[:, 1],
                            np.zeros(number_of_particles), c=fixed_colors, **shadow_kwargs)
        shadow_artists = [sx, sy, sz]

    # Draw static elements once before the loop
    fig.canvas.draw()

    writer = animation.FFMpegWriter(
        fps=fps,
        extra_args=['-vcodec', 'libx264', '-crf', '23']
    )

    with writer.saving(fig, f"{save_as}.mp4", dpi=dpi):
        for frame in range(iterations):
            pos = all_positions[frame]  # (N, 3)

            scatter._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
            update_colors(pos)

            if shadows:
                shadow_artists[0]._offsets3d = (pos[:, 0], np.full(number_of_particles, -radius), pos[:, 2])
                shadow_artists[1]._offsets3d = (np.full(number_of_particles, radius), pos[:, 1], pos[:, 2])
                shadow_artists[2]._offsets3d = (pos[:, 0], pos[:, 1], np.zeros(number_of_particles))

            fig.canvas.draw()
            writer.grab_frame()

    plt.show()
    plt.close()