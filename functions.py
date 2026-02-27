"""
Contains functions used in the simulation.
"""

import numpy as np
from tqdm import tqdm


def generate_mesh(dimension, boundaries):
    """
    Generates a mesh in the dimensions specified

    Params:
    dimensions : int (1D) or 2x1 list (2D)
        Array containing the dimensions of the rectangular grid.
        Supports 1D and 2D
    boundaries : 2x1 (1D) or 2x2 (2D) list
        Array containing the boundaries of each dimension.
        If 2D: axis 0 gives x or y, axis 1 gives lower/upper limit
    
    Returns:
    position : np.ndarray 
        Array containing the positions of the grid cells.
    velocity : np.ndarray
        Array to store the velocities in the mesh. 
        Initialises to be all 0.
        If 1D: 1-dimensional array containing x-velocity
        If 2D: first index denotes velocity component
    """
    if type(dimension) == int:
        dimensionality = 1
    elif type(dimension) == list:
        dimensionality = 2
    else: raise ValueError("Dimensions must be int for 1D, or a 2x1 list for 2D grid")

    match dimensionality:
        case 1: # code for 1D mesh generation
            # initialise position grid
            position = np.linspace(boundaries[0], boundaries[1], num = dimension)

            # initialise velocity array
            velocity = np.zeros(dimension)

        case 2: # code for 2D mesh generation
            if len(dimension) != 2:
                raise ValueError("Grid must be 2D!")

            # initialise position grid
            x = np.linspace( boundaries[0,0], boundaries[0,1], dimension[0] )
            y = np.linspace( boundaries[1,0], boundaries[1,1], dimension[1] )

            position = np.meshgrid(x,y)

            # initialise velocity array
            velocity = np.zeros( (dimensionality, dimension[0], dimension[1]) )

        case _:
            raise ValueError("Grid must be 1D or 2D")

    return position, velocity

