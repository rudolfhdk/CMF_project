"""
Contains functions used in the simulation.
"""

import numpy as np
from tqdm import tqdm


def generate_mesh(dimension, boundaries):
    """
    Generates a 1D mesh in the dimensions specified

    Params:
    dimensions : int
        The dimensions of the 1D grid.
    boundaries : 2x1 np.ndarray
        Array containing the boundaries of each dimension.
    
    Returns:
    position : 1D np.ndarray 
        Array containing the positions of the grid cells.
    grid_spacing : float
        Distance between two grid points
    """
    if type(dimension) != int:
        raise ValueError("Dimensions must be int")

    # initialise position grid
    position = np.linspace(boundaries[0], boundaries[1], num = dimension)
    grid_spacing = position[1]-position[0]

    return position, grid_spacing


def viscosity_averaging( init_viscosity, mode = "harmonicmean" ):
    """
    Makes a new viscosity array that is aligned with 
    how viscosity is used in the discretisation.
    Use this if you know your viscosity at the center of the grid cells.

    Params:
    init_viscosity : 1D np.ndarray
        The viscosities at the center of the grid cells.
    mode : str
        What averaging method to use. 
        Options: 
            harmonicmean : Harmonic mean
            arithmeticmean : Arithmetic mean
            geometricmean : Geometric mean

    Returns:
    viscosity : 1D np.ndarray
        Averaged viscosities array: viscosities at the edges of the grid cells
    """

    # pad viscosities to have values at the boundaries
    viscosity_padded = np.pad( init_viscosity, pad_width = 1, mode = "edge" )

    match mode:     # select what averaging to use to determine viscosity for differencing
        case "harmonicmean":
            viscosity = 2 * np.reciprocal(
                np.reciprocal(viscosity_padded[:-1]) + np.reciprocal(viscosity_padded[1:])
            )
        
        case "arithmeticmean":
            viscosity = (viscosity_padded[1:] + viscosity_padded[:-1])/2

        case "geometricmean":
            viscosity = np.sqrt(viscosity_padded[1:] * viscosity_padded[:-1])

    # pad viscosities once more so we can handle velocity edge layer
    viscosity = np.pad(viscosity, pad_width = 1, mode = "edge")

    return viscosity # n_cells + 3


def initialise_matrix_problem( dimension, viscosity ):
    """
    Initialises the matrix problem that solves for the velocity.
    Matrix A is filled in, d is yet to be filled using a different
    function using the pressure gradient or the average velocity.

    Params: 
    dimension : int
        The dimensions of the 1D grid.
    viscosity : 1D np.ndarray
        Array of viscosities at the edges of the grid cells
    """

    A = np.zeros( (dimension + 2, dimension + 2), dtype = float )
    d = np.zeros( dimension+2, dtype = float ) 

    for i in range(dimension):
        A[i+1,i] = -viscosity[i]
        A[i+1,i+1] = viscosity[i] + viscosity[i+1]
        A[i+1,i+2] = -viscosity[i+1]

    A[0,0] = 1
    A[-1,-1] = 1

    return A, d


def implement_pressure_gradient( d, pressure_gradient, grid_spacing ):
    """
    Fills in the vector d to enforce a given pressure gradient.
    Call this before implementing the boundary conditions.

    Params: 
    d : 1D np.ndarray
        Vector d to be filled in
    pressure_gradient : float
        The pressure gradient to be enforced
    grid_spacing : float
        The distance between two grid points
    """

    d[1:-1] -= pressure_gradient * grid_spacing**2 

    return d


def implement_lower_dirichlet_bc( A, d, bc_value ):
    """
    Modifies A and d to implement a Dirichlet boundary condition at
    the lower boundary point to have a certain value.
    """
    A[0, :] = 0
    A[0, 0] = 1
    d[0] = bc_value
    A[1, :] = 0
    A[1, 1] = 1
    d[1] = bc_value

    return A, d 


def implement_upper_dirichlet_bc( A, d, bc_value ):
    """
    Modifies A and d to implement a Dirichlet boundary condition at
    the upper boundary point to have a certain value.
    """
    A[-1, :] = 0
    A[-1, -1] = 1
    d[-1] = bc_value
    A[-2, :] = 0
    A[-2, -2] = 1
    d[-2] = bc_value

    return A, d 


def implement_lower_neumann_bc( A, d, bc_value, grid_spacing ):
    """
    Modifies A and d to implement a Neumann boundary condition at
    the lower grid point with a certain value.
    """

    A[0, :] = 0
    A[0, 0] = 1
    A[0, 2] = -1
    d[0] = -2 * bc_value * grid_spacing

    return A, d


def implement_upper_neumann_bc( A, d, bc_value, grid_spacing ):
    """
    Modifies A and d to implement a Neumann boundary condition at
    the upper grid point with a certain value.
    """

    A[-1, :] = 0
    A[-1, -3] = 1
    A[-1, -1] = -1
    d[-1] = -2 * bc_value * grid_spacing

    return A, d


def solve( A, d ): 
    """
    Solves the matrix problem and returns the solution.
    """

    solution = np.linalg.solve( A, d )

    return solution