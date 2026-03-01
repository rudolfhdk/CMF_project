"""
Contains functions used in the simulation.
"""

import numpy as np
from tqdm import tqdm


def generate_mesh(dimension, boundaries):
    """
    Generates a mesh in the dimensions specified

    Params:
    dimensions : int (1D) or 2x1 np.ndarray (2D)
        Array containing the dimensions of the rectangular grid.
        Supports 1D and 2D
    boundaries : 2x1 (1D) or 2x2 (2D) np.ndarray
        Array containing the boundaries of each dimension.
        If 2D: axis 0 gives x or y, axis 1 gives lower/upper limit
    
    Returns:
    position : np.ndarray 
        Array containing the positions of the grid cells.
    velocity : np.ndarray
        Array to store the velocities in the mesh.
        Adds one extra layer of edge cells at every boundary.
        Initial value is 0.
        If 1D: 1-dimensional array containing x-velocity
        If 2D: first index denotes velocity component
    grid_spacing : float (1D), 2x1 np.ndarray (2D)
        Distance between two grid points
    """
    if type(dimension) == int:
        dimensionality = 1
    elif type(dimension) == np.ndarray:
        dimensionality = 2
    else: raise ValueError("Dimensions must be int for 1D, or a 2x1 list for 2D grid")

    match dimensionality:
        case 1: # code for 1D mesh generation
            # initialise position grid
            position = np.linspace(boundaries[0], boundaries[1], num = dimension)
            grid_spacing = position[1]-position[0]

            # initialise velocity array
            velocity = np.zeros(dimension + 2, dtype = float)

        case 2: # code for 2D mesh generation
            if len(dimension) != 2:
                raise ValueError("Grid must be 2D!")

            # initialise position grid
            x = np.linspace( boundaries[0,0], boundaries[0,1], dimension[0] )
            y = np.linspace( boundaries[1,0], boundaries[1,1], dimension[1] )

            position = np.meshgrid(x,y)

            grid_spacing = np.array([position[1,0]-position[0,0], position[0,1]-position[0,0]])

            # initialise velocity array
            velocity = np.zeros( (dimensionality, dimension[0], dimension[1]) )

        case _:
            raise ValueError("Grid must be 1D or 2D")

    return position, velocity, grid_spacing


def viscosity_averaging( init_viscosity, mode = "harmonicmean" ):
    
    # pad viscosities to have values at the boundaries
    viscosity_padded = np.pad( init_viscosity, pad_width = 1, mode = "edge" )

    match mode:     # select what averaging to use to determine viscosity for differencing
        case "harmonicmean":
            viscosity = np.reciprocal(
                np.reciprocal(viscosity_padded[:-1]) + np.reciprocal(viscosity_padded[1:])
            )
        
        case "arithmeticmean":
            viscosity = (viscosity_padded[1:] + viscosity_padded[:-1])/2

        case "geometricmean":
            viscosity = np.sqrt(viscosity_padded[1:] * viscosity_padded[:-1])

    # pad viscosities once more so we can handle velocity edge layer
    viscosity = np.pad(viscosity, pad_width = 1, mode = "edge")

    return viscosity # n_cells + 3


def initialise_matrix_problem( dimension ):
    
    A = np.zeros( (dimension + 2, dimension + 2), dtype = float )
    d = np.zeros( dimension+2, dtype = float ) 

    return A, d


def implement_pressure_gradient( d, pressure_gradient, grid_spacing ):

    d += pressure_gradient * grid_spacing**2 

    return d


def implement_dirichlet_bc( A, d, bc_index, bc_value ):

    A[bc_index+1, bc_index+1] = 1
    d[bc_index+1] = bc_value

    return A, d 


def implement_lower_neumann_bc( A, d, bc_index, bc_value, grid_spacing ):

    A[bc_index, bc_index] = 1
    A[bc_index, bc_index+2] = -1
    d[bc_index] = -2 * bc_value * grid_spacing
    return A,d

def implement_upper_neumann_bc( A, d, bc_index, bc_value, grid_spacing ):

    A[bc_index, bc_index] = 1
    A[bc_index, bc_index+2] = -1
    d[bc_index+2] = -2 * bc_value * grid_spacing

    return A,d
