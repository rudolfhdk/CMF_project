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

def generate_pipe_mesh( 
        size_r, boundary_r, size_z, upperboundary_z, lowerboundary_z = 0 
        ):

    # uniform grid, with ghost cells
    dr = boundary_r/(size_r-1)
    r = np.linspace(-dr, boundary_r+dr, size_r+2)
    r += dr/2

    dz = (upperboundary_z-lowerboundary_z)/size_z
    z = np.linspace( lowerboundary_z-dz, upperboundary_z+dz, size_z+2 )

    rr,zz = np.meshgrid(r[1:-1], z[1:-1], sparse=False, indexing="ij")

    return r, z, np.array([rr, zz], dtype = object), np.array([dr, dz], dtype=object)

def initialise_matrix_problem( 
        r, dgrid, velocity, dynamicviscosity, density, 
        bodyforce, dP, dimensions
        ):
    
    u_theta = velocity[0]; u_z = velocity[1]
    dr = dgrid[0]; dz = dgrid[1]
    bodyforce_r = bodyforce[0]; bodyforce_z = bodyforce[1]
    viscosity = dynamicviscosity/density
    dP_r = dP[0]; dP_z = dP[1]

    # empty arrays to store coefficients
    Cr_P = np.zeros(dimensions+2)
    Cr_N = np.zeros_like(Cr_P); Cr_S = np.zeros_like(Cr_P)
    Cr_E = np.zeros_like(Cr_P); Cr_W = np.zeros_like(Cr_P); Qr = np.zeros_like(Cr_P)

    Cz_P = np.zeros_like(Cr_P); Cz_N = np.zeros_like(Cr_P); Cz_S = np.zeros_like(Cr_P)
    Cz_E = np.zeros_like(Cr_P); Cz_W = np.zeros_like(Cr_P); Qz = np.zeros_like(Cr_P)

    # coefficients of matrix problem
    # r-direction
    n = 1
    Cr_P[n:,:] = 2 * viscosity[n:,:] * (dr**2+dz**2) + \
        viscosity[n:,:]/r[n:,None]**2 * dr**2 * dz**2
    
    Cr_N[n:,:] =  1/2*dz*dr**2 * u_z[n:,:] - viscosity[n:,:] * dr**2
    Cr_S[n:,:] = -1/2*dz*dr**2 * u_z[n:,:] - viscosity[n:,:] * dr**2
    
    Cr_E[n:,:] = -1/2*viscosity[n:,:]*dz**2*dr/r[n:,None] - viscosity[n:,:] * dz**2
    Cr_W[n:,:] =  1/2*viscosity[n:,:]*dz**2*dr/r[n:,None] - viscosity[n:,:] * dz**2

    Qr[n:,:] = bodyforce_r[n:,:] * dz**2 * dr**2

    # # implement Neumann BC around r = 0
    # Cr_N[1,:] = 0; Cr_S[1,:] = 0
    # Cr_E[1,:] = 0; Cr_W[1,:] = -1
    # Cr_P[1,:] = 1; Qr[1,:] = 0

    # z-direction
    m = 1
    Cz_P[m:,:] = 2 * viscosity[m:,:] * (dr**2+dz**2)

    Cz_N[m:,:] =  1/2*dz*dr**2 * u_z[m:,:] - viscosity[m:,:] * dr**2
    Cz_S[m:,:] = -1/2*dz*dr**2 * u_z[m:,:] - viscosity[m:,:] * dr**2

    Cz_E[m:,:] = -1/2*viscosity[m:,:]*dz**2*dr/r[m:,None] - viscosity[m:,:] * dz**2
    Cz_W[m:,:] =  1/2*viscosity[m:,:]*dz**2*dr/r[m:,None] - viscosity[m:,:] * dz**2

    Qz[m:,:] = -dr**2*dz**2/density * dP_z[m:,:] + dr**2*dz**2*bodyforce_z[m:,:]

    # # implement Neumann BC around r = 0
    # Cz_N[1,:] = 0; Cz_S[1,:] = 0
    # Cz_E[1,:] = 0; Cz_W[1,:] = -1
    # Cz_P[1,:] = 1; Qz[1,:] = 0

    return np.array([Cr_P,Cr_N,Cr_S,Cr_E,Cr_W,Qr]), np.array([Cz_P,Cz_N,Cz_S,Cz_E,Cz_W,Qz])

def wallDirichletBC(Cr, Cz, u_r_wall, u_z_wall):
    
    Cr[1:5,-1,:] = 0
    Cr[0,-1,:] = 1
    Cr[5,-1,:] = u_r_wall
    
    Cz[1:5,-1,:] = 0
    Cz[0,-1,:] = 1
    Cz[5,-1,:] = u_z_wall

    return Cr, Cz

def wallNeumannBC(Cr, Cz, dgrid, du_r_wall, du_z_wall):

    Cr[:,-2,:] = 0
    Cr[0,-2,:] = 1
    Cr[4,-2,:] = -1
    Cr[5,-2,:] = dgrid[0] * du_r_wall

    Cz[:,-2,:] = 0
    Cz[0,-2,:] = 1
    Cz[4,-2,:] = -1
    Cz[5,-2,:] = dgrid[0] * du_z_wall

    return Cr, Cz

def inletDirichletBC(Cr, Cz, u_r_inlet, u_z_inlet):

    Cr[1:5,:,1] = 0
    Cr[0,:,1] = 1
    Cr[5,:,1] = u_r_inlet
    
    Cz[1:5,:,1] = 0
    Cz[0,:,1] = 1
    Cz[5,:,1] = u_z_inlet

    return Cr, Cz

def outletNeumannBC(Cr, Cz, dgrid, du_r_outlet, du_z_outlet):

    Cr[:,:,-2] = 0
    Cr[0,:,-2] = 1
    Cr[2,:,-2] = -1
    Cr[5,:,-2] = dgrid[1] * du_r_outlet

    Cz[:,:,-2] = 0
    Cz[1,:,-2] = 1
    Cz[2,:,-2] = -1
    Cz[5,:,-2] = 2 * dgrid[1] * du_z_outlet

    return Cr, Cz

def solve_northsouth( Cr, Cz, u_r, u_z, dimensions, 
        convergence = 1e-3, maxiterations = 1000 
        ): 
    """
    Solves the matrix problem and returns the solution.
    """
    # unpack r-coefficients
    ar = Cr[1]
    br = Cr[0]
    cr = Cr[2]
    dr = np.zeros_like(Cr[5])
    dr[0] = Cr[5][0]
    dr[-1] = Cr[5][-1]

    # unpack z-coefficients
    az = Cz[1]
    bz = Cz[0]
    cz = Cz[2]
    dz = np.zeros_like(Cz[5])
    dz[0] = Cz[5][0]
    dz[-1] = Cz[5][-1]

    # solve line-by-line in north-south direction, and sweep over all radial coordinates
    # iteratively until converged

    previous_r = u_r
    change_r = 1
    iteration = 0
    while np.max(change_r) > convergence and iteration < maxiterations:
        
        dr[1:-1] = Cr[5][1:-1] - Cr[3][1:-1] * previous_r[2:] - Cr[4][1:-1] * previous_r[:-2]
        print("iteration", iteration)
        
        solution_r = np.zeros_like(previous_r)
        for i in (range(1, dimensions[0]-1)): 
            solution_r[i] = TDMAsolver( ar[i], br[i], cr[i], dr[i] )

        change_r = np.abs(solution_r - previous_r)
        previous_r = solution_r
        iteration += 1

    print("u_r converged")

    previous_z = u_z
    change_z = 1
    iteration = 0
    while np.max(change_z) > convergence and iteration < maxiterations:

        dz[1:-1] = Cz[5][1:-1] - Cz[3][1:-1] * previous_z[2:] - Cz[4][1:-1] * previous_z[:-2]
        print("iteration", iteration)
        solution_z = np.zeros_like(previous_z)
        for i in (range(1, dimensions[0]-1)):
            solution_z[i] = TDMAsolver( az[i], bz[i], cz[i], dz[i] )

        solution_z[0] = solution_z[1]

        change_z = np.abs(solution_z - previous_z)
        previous_z = solution_z
        iteration +=1

    print("u_z converged")

    return solution_r, solution_z

def solve_eastwest( Cr, Cz, u_r, u_z, dimensions, 
        convergence = 1e-3, maxiterations = 1000 
        ): 
    """
    Solves the matrix problem and returns the solution.
    """
    # unpack r-coefficients
    ar = Cr[3]
    br = Cr[0]
    cr = Cr[4]
    dr = np.zeros_like(Cr[5])
    dr[:,0] = Cr[5][:,0]
    dr[:,-1] = Cr[5][:,-1]
    print(len(ar))
    print(dimensions)
    # unpack z-coefficients
    az = Cz[3]
    bz = Cz[0]
    cz = Cz[4]
    dz = np.zeros_like(Cz[5])
    dz[:,0] = Cz[5][:,0]
    dz[:,-1] = Cz[5][:,-1]

    # solve line-by-line in east-west direction, and sweep over all axial coordinates
    # iteratively until converged

    previous_r = u_r
    change_r = 1
    iteration = 0
    while np.max(change_r) > convergence and iteration < maxiterations:
        
        dr[:,1:-1] = Cr[5][:,1:-1] - Cr[1][:,1:-1] * previous_r[:,2:] - \
            Cr[2][:,1:-1] * previous_r[:,:-2]
        print("iteration", iteration)
        
        solution_r = np.zeros_like(previous_r)
        for i in (range(1, dimensions[1]-1)): 
            solution_r[:,i] = TDMAsolver( ar[:,i], br[:,i], cr[:,i], dr[:,i] )

        change_r = np.abs(solution_r - previous_r)
        previous_r = solution_r
        iteration += 1

    print("u_r converged")

    previous_z = u_z
    change_z = 1
    iteration = 0
    while np.max(change_z) > convergence and iteration < maxiterations:

        dz[:,1:-1] = Cz[5][:,1:-1] - Cz[1][:,1:-1] * previous_z[:,2:] - \
            Cz[2][:,1:-1] * previous_z[:,:-2]
        print("iteration", iteration)
        solution_z = np.zeros_like(previous_z)
        for i in (range(1, dimensions[1]-1)):
            solution_z[:,i] = TDMAsolver( az[:,i], bz[:,i], cz[:,i], dz[:,i] )
        
        solution_z[:,0] = solution_z[:,1]
            
        change_z = np.abs(solution_z - previous_z)
        previous_z = solution_z
        iteration +=1

    print("u_z converged")

    return solution_r, solution_z

from numba import jit, f8
## Tri Diagonal Matrix Algorithm(a.k.a Thomas algorithm) solver
@jit(f8[:] (f8[:],f8[:],f8[:],f8[:] ))
def TDMAsolver(a, b, c, d):
    '''
    TDMA solver, a b c d can be NumPy array type or Python list type.
    refer to http://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm
    and to http://www.cfd-online.com/Wiki/Tridiagonal_matrix_algorithm_-_TDMA_(Thomas_algorithm). 
    taken from https://gist.github.com/TheoChristiaanse/d168b7e57dd30342a81aa1dc4eb3e469
    '''
    nf = len(d) # number of equations
    ac, bc, cc, dc = map(np.array, (a, b, c, d)) # copy arrays
    for it in range(1, nf):
        mc = ac[it-1]/bc[it-1]
        # print(it, bc[it])
        bc[it] = bc[it] - mc*cc[it-1] 
        dc[it] = dc[it] - mc*dc[it-1]
        	    
    xc = bc
    xc[-1] = dc[-1]/bc[-1]

    for il in range(nf-2, -1, -1):
        xc[il] = (dc[il]-cc[il]*xc[il+1])/bc[il]

    return xc