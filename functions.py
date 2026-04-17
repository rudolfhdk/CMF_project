"""
Contains functions used in the simulation.
"""

import numpy as np
from tqdm import tqdm

def generate_mesh( 
        size_r, boundary_r, size_z, upperboundary_z, lowerboundary_z = 0 
        ):

    # uniform grid, with ghost cells
    dr = boundary_r/(size_r-1/2)
    r = np.arange(-dr/2, boundary_r + 2*dr, dr)

    dz = (upperboundary_z-lowerboundary_z)/size_z
    z = np.linspace( lowerboundary_z-dz, upperboundary_z+dz, size_z+2 )

    rr, zz = np.meshgrid(r, z, sparse=False, indexing="ij")

    # re-ordering positions for legibility
    rP = rr[1:-1,1:-1]
    rE = rr[2:  ,1:-1]; rW = rr[ :-2,1:-1]
    # rN = rr[1:-1,2:  ]; rS = rr[1:-1, :-2]

    zP = zz[1:-1,1:-1]
    # zE = zz[2:  ,1:-1]; zW = zz[ :-2,1:-1]
    zN = zz[1:-1,2:  ]; zS = zz[1:-1, :-2]

    # calculate positions of faces
    # (positions given at center of cells W, P, E, etc.,
    # e.g., re is halfway between rE and rP)
    re = ( rE + rP )/2; rw = ( rP + rW )/2
    zn = ( zN + zP )/2; zs = ( zP + zS )/2

    rcell = ( rP, rE, re, rW, rw )
    zcell = ( zP, zN, zn, zS, zs )

    return rr, zz, rcell, zcell

def build_matrix(
        rcell: tuple, zcell: tuple, w, mP, m_ew, m_ns, rho, g
        ):

    ( rP, rE, re, rW, rw ) = rcell
    ( zP, zN, zn, zS, zs ) = zcell

    # calculate axial velocity at faces, using CDS
    wn = ( w[:,2:  ] + w[:,1:-1] )/2
    ws = ( w[:,1:-1] + w[:, :-2] )/2

    # re-ordering viscosity for readability
    # (assumes staggered grid for viscosity mu)
    me = m_ew[1:,:]; mw = m_ew[:-1,:]
    mn = m_ns[:,1:]; ms = m_ns[:,:-1]

    # calculating convective fluxes 
    Fn = rho * (re**2 - rw**2)/2 * wn
    Fs = rho * (re**2 - rw**2)/2 * ws

    # calculating diffusive fluxes
    De = (zn - zs)/(rE - rP) * me * re
    Dw = (zn - zs)/(rP - rW) * mw * rw

    Dn = (re**2 - rw**2)/2 * mn/(zN - zP)
    Ds = (re**2 - rw**2)/2 * ms/(zP - zS)    

    # calculating coefficients of linearised problem
    q = g * (re**2 - rw**2)/2 * (zn - zs)

    aE = -De; aW = -Dw 
    # upwinding scheme used here
    aN = -Dn - np.maximum( -Fn/2, np.zeros_like(Fn) )
    aS = -Ds - np.maximum(  Fs/2, np.zeros_like(Fs) )
    # aP has an extra source term dependent on vP due to geometry
    aP = - (aE + aW + aN + aS) + mP/rP**2 * (re**2 - rw**2)/2 * (zn - zs)

    return (aP, aE, aW, aN, aS, q)


def build_matrix_v(
        r, dr, dz, w, # w is the axial velocity, for convective terms
        dynamicviscosity, density, bodyforce, dimensions
        ):
    """
    Calculates the coefficients for the matrix problem for velocity
    in direction theta, according to the derived discretisation of 
    cylindrical N-S. Assumes uniform grid size.
    """
    nu = dynamicviscosity/density # kinematic viscosity

    # initialise arrays for coefficients
    CP = np.zeros(dimensions + 2)
    CN = CP.copy(); CS = CP.copy(); CE = CP.copy(); CW = CP.copy()
    QP = CP.copy()

    # compute coefficients for discretisation
    CP = nu * ( 2 * (dz**2 + dr**2) + (dr**2 * dz**2)/r[:,None]**2 )
    CN =   (dz * dr**2/2) * w - nu * dr**2
    CS = - (dz * dr**2/2) * w - nu * dr**2
    CE = - dz**2 * nu * (1 + dr/(2*r[:,None]))
    CW = - dz**2 * nu * (1 - dr/(2*r[:,None]))
    QP = bodyforce * dr**2 * dz**2

    # special case at first grid point bordering the axis
    CP[0,:] = nu[0,:] * (6*dz**2 + 2*dr**2)
    CE[0,:] = -2 * nu[0,:] * dz**2
    CW[0,:] = 0

    # wrap it all in a dict
    C = {}
    C["P"] = CP
    C["N"] = CN; C["S"] = CS
    C["E"] = CE; C["W"] = CW
    C["Q"] = QP

    return C
    
def build_matrix_w(
        r, dr, dz, w, # w is the axial velocity, for convective terms
        dynamicviscosity, density, bodyforce, dP, dimensions
        ):
    """
    Calculates the coefficients for the matrix problem for axial velocity
    according to the derived discretisation of cylindrical N-S. 
    Assumes uniform grid size.
    """
    nu = dynamicviscosity/density # kinematic viscosity

    # initialise arrays for coefficients
    CP = np.zeros(dimensions + 2)
    CN = CP.copy(); CS = CP.copy(); CE = CP.copy(); CW = CP.copy()
    QP = CP.copy()

    # compute coefficients for discretisation
    CP = nu * 2 * (dz**2 + dr**2)
    CN =   (dz * dr**2/2) * w - nu * dr**2
    CS = - (dz * dr**2/2) * w - nu * dr**2
    CE = - dz**2 * nu * (1 + dr/(2*r[:,None]))
    CW = - dz**2 * nu * (1 - dr/(2*r[:,None]))
    QP = (bodyforce - dP/density) * dr**2 * dz**2

    # special case at first grid point bordering the axis
    CP[0,:] = nu[0,:] * (2*dz**2 + 2*dr**2)
    CE[0,:] = -2 * nu[0,:] * dz**2
    CW[0,:] = 0

    # wrap it all in a dict
    C = {}
    C["P"] = CP
    C["N"] = CN; C["S"] = CS
    C["E"] = CE; C["W"] = CW
    C["Q"] = QP

    return C


def wallDirichletBC(
        C, values
        ):

    # modify second to last index, because of ghost cell layer behind the wall
    C["P"][-2,:] = 1
    C["N"][-2,:] = 0; C["S"][-2,:] = 0; C["E"][-2,:] = 0; C["W"][-2,:] = 0
    C["Q"][-2,:] = values

    # add flag to dict to specify BC
    C["wallBC"] = "Dirichlet"

    return C

def wallNeumannBC(
        C, values, dr
        ):
    
    # modify second to last index, because of ghost cell layer behind the wall
    # the north and south neighbours are left alone, they are handled in the source term later
    C["W"][-2,:] = C["W"][-2,:] + C["E"][-2,:]
    C["Q"][-2,:] = C["Q"][-2,:] - 2 * values * dr * C["E"][-2,:]
    C["E"][-2,:] = 0

    # add flag to dict to specify BC
    C["wallBC"] = "Neumann"

    return C

def inletDirichletBC(
        C, values, index = 1
        ):

    # modify second index, because of ghost cell layer before the inlet
    C["P"][:,index] = 1
    C["N"][:,index] = 0; C["S"][:,index] = 0; C["E"][:,index] = 0; C["W"][:,index] = 0
    C["Q"][:,index] = values

    # add flag to dict to specify BC
    C["inletBC"] = "Dirichlet"

    return C

def outletDirichletBC(
        C, values, index = -2
        ):
    
    # just use the other function but at the outlet
    # modify second to last index, because of ghost cell layer before the outlet
    C = inletDirichletBC(C, values, index)

    return C

def inletNeumannBC(
        C, values, dz
        ):
    
    # modify second index, because of ghost cell layer before the inlet
    # the east and west neighbours are left alone because they're handled in the source term later
    C["N"][:,1] = C["N"][:,1] + C["S"][:,1]
    C["Q"][:,1] = C["Q"][:,1] + 2 * values * dz * C["S"][:,1]
    C["S"][:,1] = 0

    # add flag to dict to specify BC
    C["inletBC"] = "Neumann"

    return C

def outletNeumannBC(
        C, values, dz
        ):
    
    # modify second to last index, because of ghost cell layer after the outlet
    # the east and west neighbours are left alone because they're handled in the source term later
    C["S"][:,-2] = C["S"][:,-2] + C["N"][:,-2]
    C["Q"][:,-2] = C["Q"][:,-2] - 2 * values * dz * C["N"][:,-2]
    C["N"][:,-2] = 0

    # add flag to dict to specify BC
    C["outletBC"] = "Neumann"

    return C

def applyBCs(
        C, dz, inletBC, inletvalues , 
        outletBC, outletvalues,
        wallBC, wallvalues
        ):
    
    # inlet
    match inletBC:
        case "Dirichlet":
            C = inletDirichletBC(C, inletvalues)
        case "Neumann":
            C = inletNeumannBC(C, inletvalues, dz)
        case _:
            raise ValueError("Invalid inlet BC name, must be 'Neumann' or 'Dirichlet'")
    # outlet
    match outletBC:
        case "Dirichlet":
            C = outletDirichletBC(C, outletvalues)
        case "Neumann":
            C = outletNeumannBC(C, outletvalues, dz)
        case _:
            raise ValueError("Invalid outlet BC name, must be 'Neumann' or 'Dirichlet'")
    # wall
    match wallBC:
        case "Dirichlet":
            C = wallDirichletBC(C, wallvalues)
        case "Neumann":
            C = wallNeumannBC(C, wallvalues, dz)
        case _:
            raise ValueError("Invalid wall BC name, must be 'Neumann' or 'Dirichlet'")
        
    return C
            

def solve_w( 
        r, dr, dz, guess_w, # w is the axial velocity, for convective terms
        dynamicviscosity, density, bodyforce, dP, dimensions,
        inletBC = "Dirichlet", inletvalues = 1, 
        outletBC = "Neumann", outletvalues = 0,
        wallBC = "Dirichlet", wallvalues = 0,
        sweepdirection = "r", convergence = 1e-3, 
        miniterations = 100, maxiterations = 10000
        ):
    
    
    previous_w = guess_w
    maxchange = 1
    iteration = 0
    solution = np.zeros_like(guess_w)
    Q = np.zeros_like(guess_w)

    while (iteration <= miniterations) or (maxchange > convergence and (iteration <= maxiterations)):
        
        # calculate coefficients, we have to do this every iteration because of the convection
        C = build_matrix_w(r, dr, dz, previous_w, dynamicviscosity, density, bodyforce, dP, dimensions)
        
        C = applyBCs(C, dz, inletBC, inletvalues, outletBC, outletvalues, wallBC, wallvalues)

        match sweepdirection:
        
            case "r": 

                # unpack coefficients
                a = C["S"][:,1:]; b = C["P"]; c = C["N"][:,:-1]

                # modify source term to take east and west neighbours
                Q[1:-1,:] = C["Q"][1:-1,:] - C["E"][1:-1,:] * previous_w[2:,:] - C["W"][1:-1,:] * previous_w[:-2,:]

                for i in range(1, dimensions[0] - 1):
                    solution[i] = TDMAsolver( a[i,:], b[i,:], c[i,:], Q[i,:] )

            case "z": 

                # unpack coefficients
                a = C["W"][1:,:]; b = C["P"]; c = C["E"][:-1,:]

                # modify source term to take north and south neighbours
                Q[:,1:-1] = C["Q"][:,1:-1] - C["N"][:,1:-1] * previous_w[:,2:] - C["S"][:,1:-1] * previous_w[:,:-2]

                for i in range(1, dimensions[1] - 1):
                    solution[:,i] = TDMAsolver( a[:,i], b[:,i], c[:,i], Q[:,i] )

            case _:
                raise ValueError("sweepdirection must be 'r' or 'z'")

        maxchange = np.max(np.abs( solution - previous_w ))
        previous_w = solution
        iteration += 1
        
    if iteration > maxiterations:
        print("Exceeded maximum number of iterations") 
    elif iteration < miniterations:
        print("Something must have really gone wrong")
    else: 
        print("Converged in ", iteration, " iterations")

    return solution

def solve_v( 
        r, dr, dz, v, w, # w is the axial velocity, for convective terms
        dynamicviscosity, density, bodyforce, dimensions,
        inletBC = "Dirichlet", inletvalues = 1, 
        outletBC = "Neumann", outletvalues = 0,
        wallBC = "Dirichlet", wallvalues = 0,
        sweepdirection = "r", convergence = 1e-3, 
        miniterations = 100, maxiterations = 10000
        ):

    # calculate coefficients. Here, we don't need to do it every iteration because w is not modified anymore
    C = build_matrix_v(r, dr, dz, w, dynamicviscosity, density, bodyforce, dimensions)
    
    C = applyBCs(C, dz, inletBC, inletvalues, outletBC, outletvalues, wallBC, wallvalues)

    # unpack coefficients
    a = C["S"][:,1:]; b = C["P"]; c = C["N"][:,:-1]    
    previous_v = v
    maxchange = 1
    iteration = 0
    solution = np.zeros_like(v)
    Q = np.zeros_like(v)

    while (iteration <= miniterations) or (maxchange > convergence and (iteration <= maxiterations)):

        match sweepdirection:
            
            case "r": 

                # modify source term to take east and west neighbours
                Q[1:-1,:] = C["Q"][1:-1,:] - C["E"][1:-1,:] * previous_v[2:,:] - C["W"][1:-1,:] * previous_v[:-2,:]

                for i in range(1, dimensions[0] - 1):
                    solution[i] = TDMAsolver( a[i,:], b[i,:], c[i,:], Q[i,:] )

            case "z": 

                # modify source term to take north and south neighbours
                Q[:,1:-1] = C["Q"][:,1:-1] - C["N"][:,1:-1] * previous_v[:,2:] - C["S"][:,1:-1] * previous_v[:,:-2]

                for i in range(1, dimensions[1] - 1):
                    solution[:,i] = TDMAsolver( a[:,i], b[:,i], c[:,i], Q[:,i] )

            case _:
                raise ValueError("sweepdirection must be 'r' or 'z'")
        
        maxchange = np.max(np.abs( solution - previous_v ))
        previous_v = solution
        iteration += 1

    if iteration > maxiterations:
        print("Exceeded maximum number of iterations") 
    elif iteration < miniterations:
        print("Something must have really gone wrong")
    else: 
        print("Converged in ", iteration, " iterations")

    return solution


def _linebylineTDMA( 
        C, u, dimensions, sweepdirection = "r", convergence = 1e-3, maxiterations = 1000 
        ):
    
    Q = np.zeros_like(C["Q"])

    # solve in given sweep direction
    match sweepdirection:
        
        case "r": 

            # solve iteratively without ghost cells
            previous_u = u
            maxchange = 1
            iteration = 0
            solution = np.zeros_like(u)

            while maxchange > convergence and iteration < maxiterations:

                # unpack coefficients
                a = C["S"][:,1:]; b = C["P"]; c = C["N"][:,:-1]

                # modified source term
                Q[1:-1,:] = C["Q"][1:-1,:] - C["E"][1:-1,:] * previous_u[2:,:] - C["W"][1:-1,:] * previous_u[:-2,:]

                for i in range(1, dimensions[0] - 1):
                    solution[i] = TDMAsolver( a[i,:], b[i,:], c[i,:], Q[i,:] )

                maxchange = np.max( solution - previous_u )
                previous_u = solution
                iteration += 1

            print("converged or too many iterations")




        case "z": 

            a = C["W"]; b = C["P"]; c = C["E"]

            Q[:,1:-1] = C["Q"][:,1:-1] - C["N"][:,1:-1] * u[:,2:] - C["S"][:,1:-1] * u[:,:-2]
        
        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")
        

    return solution
        
    

def _solve( Cr, Cz, u_r, u_z, dimensions, 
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
        # print("iteration", iteration)
        solution_z = np.zeros_like(previous_z)
        for i in (range(1, dimensions[1]-1)):
            # print("i", i)
            solution_z[i] = TDMAsolver( az[i], bz[i], cz[i], dz[i] )
        
        change_z = np.abs(solution_z - previous_z)
        # print((change_z))
        previous_z = solution_z
        iteration +=1

    print("u_z converged")

    return solution_r, solution_z

from numba import jit, f8
## Tri Diagonal Matrix Algorithm(a.k.a Thomas algorithm) solver
@jit(f8[:] (f8[:],f8[:],f8[:],f8[:] ), forceobj = True)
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