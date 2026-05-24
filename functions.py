"""
Contains functions used in the simulation.
"""

import numpy as np
from tqdm import tqdm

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
        mc = ac[(it-1)]/bc[(it-1)]
        # print(it, bc[it])
        bc[it] = bc[it] - mc*cc[(it-1)] 
        dc[it] = dc[it] - mc*dc[(it-1)]
        	    
    xc = bc
    xc[(-1)] = dc[(-1)]/bc[(-1)]

    for il in range(nf-2, -1, -1):
        xc[il] = (dc[il]-cc[il]*xc[(il+1)])/bc[il]

    return xc

# my code
def generate_mesh( 
        N_r, boundary_r, N_z, boundary_z, rgridtype = "avoidr=0"
        ):
    """
    Generates a pipe mesh (see notebook + markdown).

    Params:
    N_r : int
        Number of interior and boundary cells in r-direction
    boundary_r : float
        Radius of the cylinder
    N_z : int
        Number of interior and boundary cells in z-direction
    boundary_z : float
        Length of the cylinder

    Returns:
    rr : array [1+N_r+1]x[1+N_z+1]
        Meshgrid r-positions
    zz : array [1+N_r+1]x[1+N_z+1]
        Meshgrid z-positions
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)
    """
    match rgridtype:
        case "avoidr=0":
            # uniform grid, with ghost cells, avoiding r = 0
            dr = boundary_r/(N_r-1/2)
            # r = np.arange(-dr/2, boundary_r + 2*dr, dr)
            r = np.linspace(-dr/2, boundary_r+dr, N_r+2)
        case "withr=0":
            # uniform grid with ghost cells
            dr = boundary_r/(N_r-1)
            r = np.linspace(-dr, boundary_r+dr, N_r+2)

    dz = (boundary_z)/(N_z-1)
    z = np.linspace( -dz, boundary_z+dz, N_z+2 )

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

def build_matrix_v(
        rcell: tuple, zcell: tuple, v, w, mP, g, rho = 1e3, rgridtype = "avoidr=0"
        ):
    """
    Calculates the coefficients of the discretised problem 
    for the angular velocity v

    Params:
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)
    w : array [1+N_r+1]x[1+N_z+1]
        Axial velocity at the center of each grid cell (including ghost cells)
    mP : array [1+N_r+1]x[1+N_z+1]
        Viscosity at the center each grid cell (including ghost cells)
    m_ew : array [N_r+1]x[N_z]
        Viscosity at the east-west faces between grid cells
    m_ns : array [N_r]x[N_z+1]
        Viscosity at the north-south faces between grid cells
    g : array [N_r]x[N_z]
        Body force at the center of each grid cell (excluding ghost cells)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( rP, rE, re, rW, rw ) = rcell
    ( zP, zN, zn, zS, zs ) = zcell

    # viscosity at interior cells
    mcell = mP[1:-1,1:-1]

    # calculate axial velocity at faces, using CDS
    wn = ( w[1:-1,2:  ] + w[1:-1,1:-1] )/2
    ws = ( w[1:-1,1:-1] + w[1:-1, :-2] )/2

    # velocity for source terms
    vP = v[1:-1,1:-1]
    
    # just interpolate the viscosity at the faces
    me = (mP[2:  ,1:-1]+mP[1:-1,1:-1])/2; mw = (mP[1:-1,1:-1] + mP[0:-2,1:-1])/2
    mn = (mP[1:-1,2:  ]+mP[1:-1,1:-1])/2; ms = (mP[1:-1,1:-1] + mP[1:-1,0:-2])/2

    # calculating convective fluxes 
    Fn = rho * (re**2 - rw**2)/2 * wn
    Fs = rho * (re**2 - rw**2)/2 * ws

    # calculating diffusive fluxes
    De = (zn - zs)/(rE - rP) * me * re
    Dw = (zn - zs)/(rP - rW) * mw * rw

    Dn = (re**2 - rw**2)/2 * mn/(zN - zP)
    Ds = (re**2 - rw**2)/2 * ms/(zP - zS)    

    # calculating coefficients of linearised problem
    aE = De; aW = Dw 
    # upwinding scheme used here
    aN = (Dn + np.maximum( -Fn, np.zeros_like(Fn) ))
    aS = (Ds + np.maximum(  Fs, np.zeros_like(Fs) ))

    match rgridtype:
        case "avoidr=0":
            aP = np.zeros_like(aN)
            q = np.zeros_like(aN)

            # at r = dr/2 we only have flux going eastward, not westward
            aW[0,:] = 0
            aP[0,:] = (aN[0,:] + aS[0,:] + aE[0,:] + aW[0,:]) + (Fn - Fs)[0,:]
            q[0,:] = g[0,:] * (re[0,:]**2 - rw[0,:]**2)/2 * (zn[0,:] - zs[0,:])

            # calculate the rest of the coefficients
            aP[1:,:] = (aN[1:,:] + aS[1:,:] + aE[1:,:] + aW[1:,:]) + (Fn-Fs)[1:,:] \
                + mcell[1:,:]/rP[1:,:] * (re[1:,:]-rw[1:,:]) * (zn[1:,:] - zs[1:,:])
            q[1:,:] = g[1:,:] * (re[1:,:]**2 - rw[1:,:]**2)/2 * (zn[1:,:] - zs[1:,:]) \
                    #   - mcell[1:,:]/rP[1:,:] * (re[1:,:]-rw[1:,:]) * (zn[1:,:]-zs[1:,:]) * vP[1:,:]

        case "withr=0":
            aP = np.zeros_like(aN)
            q = np.zeros_like(aN)

            # explicitly enforce v = 0 at r = 0
            aP[0,:] = 1
            aE[0,:] = 0; aW[0,:] = 0; aN[0,:] = 0; aS[0,:] = 0
            q[0,:] = 0

            # calculate the rest of the coefficients
            aP[1:,:] = (aN[1:,:] + aS[1:,:] + aE[1:,:] + aW[1:,:]) + (Fn-Fs)[1:,:] \
                + mcell[1:,:]/rP[1:,:] * (re[1:,:]-rw[1:,:]) * (zn[1:,:] - zs[1:,:])
            q[1:,:] = g[1:,:] * (re[1:,:]**2 - rw[1:,:]**2)/2 * (zn[1:,:] - zs[1:,:]) \
                # - mcell[1:,:]/rP[1:,:] * (re[1:,:]-rw[1:,:])* (zn[1:,:]-zs[1:,:]) * vP[1:,:]
            


    return (aP, aE, aW, aN, aS, q)

def axisNeumannBC(
        acell
        ):
    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); q_new = q.copy()
    
    index = 0
    aP_new[index,:] =  np.ones_like(aP[index,:])
    aE_new[index,:] = -np.ones_like(aE[index,:]); 
    aW_new[index,:] =  np.zeros_like(aW_new[index,:])
    aS_new[index,:] =  np.zeros_like(aN[index,:]); aS_new[index,:] = np.zeros_like(aS_new[index,:])
    q_new [index,:] =  0

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def wallDirichletBC(
        acell, values
        ):
    """
    Modifies the coefficients such that the pipe wall satisfies a Dirichlet BC,
    so for quantity x, enforces x(r=R,z) = f(z).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_z]
        Value at the wall for the Dirichlet BC, so f(z)
    
    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); q_new = q.copy()

    aP_new[-1,:] = np.ones_like(aP[-1,:])
    aE_new[-1,:] = np.zeros_like(aE[-1,:]); aW_new[-1,:] = np.zeros_like(aW_new[-1,:])
    aS_new[-1,:] = np.zeros_like(aN[-1,:]); aS_new[-1,:] = np.zeros_like(aS_new[-1,:])
    q_new [-1,:] = values

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def wallNeumannBC(
        acell, values, rcell
        ):
    """
    Modifies the coefficients such that the pipe wall satisfies a Neumann BC,
    so for quantity x, enforces dx/dr(r=wall,z) = f(z).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the wall for the Neumann BC, so f(z)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( rP, rE, re, rW, rw ) = rcell
    ( aP, aE, aW, aN, aS, q ) = acell

    aW_new = aW.copy(); aE_new = aE.copy(); q_new = q.copy()
    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()

    aW_new[-1,:] = aW[-1,:] + aE[-1,:]
    q_new [-1,:] = values - ( (rE-rW)*aE )[-1,:]
    aE_new[-1,:] = np.zeros_like(aE[-1,:])

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def wallNeumannBC2(
        acell, values, rcell
        ):
    """
    Modifies the coefficients such that the pipe wall satisfies a Neumann BC,
    so for quantity x, enforces dx/dr(r=wall,z) = f(z).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the wall for the Neumann BC, so f(z)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( rP, rE, re, rW, rw ) = rcell
    ( aP, aE, aW, aN, aS, q ) = acell

    aW_new = aW.copy(); aE_new = aE.copy(); q_new = q.copy()
    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()

    aW_new[-1,:] = 1
    aP_new[-1,:] = 1
    q_new [-1,:] = values * ( (rP[-1,:]-rW[-1,:]) )
    aE_new[-1,:] = np.zeros_like(aE[-1,:])
    aN_new[-1,:] = np.zeros_like(aN[-1,:]); aS_new[-1,:] = np.zeros_like(aS[-1,:])

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def inletDirichletBC(
        acell, values
        ):
    """
    Modifies the coefficients such that the pipe inlet satisfies a Dirichlet BC,
    so for quantity x, enforces x(r,z=inlet) = f(r).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the inlet for the Dirichlet BC, so f(r)
    
    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); q_new  = q.copy()

    # modify second to last index, because of ghost cell layer behind the wall
    aP_new[:,0] = np.ones_like( aP[:,0])
    aN_new[:,0] = np.zeros_like(aN[:,0]); aS_new[:,0] = np.zeros_like(aS[:,0]) 
    aE_new[:,0] = np.zeros_like(aE[:,0]); aW_new[:,0] = np.zeros_like(aW[:,0])
    q_new [:,0]  = values

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def outletDirichletBC(
        acell, values
        ):
    """
    Modifies the coefficients such that the pipe outlet satisfies a Dirichlet BC,
    so for quantity x, enforces x(r,z=outlet) = f(r).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the outlet for the Dirichlet BC, so f(r)
    
    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); q_new  = q.copy()

    # modify second to last index, because of ghost cell layer behind the wall
    aP_new[:,-1] = np.ones_like( aP[:,-1])
    aN_new[:,-1] = np.zeros_like(aN[:,-1]); aS_new[:,-1] = np.zeros_like(aS[:,-1]) 
    aE_new[:,-1] = np.zeros_like(aE[:,-1]); aW_new[:,-1] = np.zeros_like(aW[:,-1])
    q_new [:,-1]  = values

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def inletNeumannBC(
        acell, values, zcell
        ):
    """
    Modifies the coefficients such that the pipe inlet satisfies a Neumann BC,
    so for quantity x, enforces dx/dz(r,z=inlet) = f(r).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the inlet for the Neumann BC, so f(r)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """
    ( zP, zN, zn, zS, zs ) = zcell
    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); q_new = q.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); aP_new = aP.copy()

    aN_new[:,0] = aS[:,0] + aN[:,0]
    q_new [:,0] = values + ( (zN[:,0]-zS[:,0])*aS[:,0] )
    aS_new[:,0] = np.zeros_like(aS[:,0])
    # aE_new[:,0] = np.zeros_like(aE[:,0]); aW_new[:,0] = np.zeros_like(aW[:,0])

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def inletNeumannBC2(
        acell, values, zcell
        ):
    """
    Modifies the coefficients such that the pipe inlet satisfies a Neumann BC,
    so for quantity x, enforces dx/dz(r,z=inlet) = f(r).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the inlet for the Neumann BC, so f(r)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """
    ( zP, zN, zn, zS, zs ) = zcell
    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); q_new = q.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); aP_new = aP.copy()

    aP_new[:,0] = np.ones_like(aS[:,0])
    aN_new[:,0] = np.ones_like(aS[:,0])
    q_new [:,0] = -values * ( (zN[:,0]-zP[:,0]) )
    aS_new[:,0] = np.zeros_like(aS[:,0])
    aE_new[:,0] = np.zeros_like(aE[:,0]); aW_new[:,0] = np.zeros_like(aW[:,0])
    

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def outletNeumannBC(
        acell, values, zcell
        ):
    """
    Modifies the coefficients such that the pipe outlet satisfies a Neumann BC,
    so for quantity x, enforces dx/dz(r,z=outlet) = f(r).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the inlet for the Neumann BC, so f(r)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( zP, zN, zn, zS, zs ) = zcell
    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); q_new = q.copy()
    aW_new = aW.copy(); aE_new = aE.copy()

    aS_new[:,-1] = aN[:,-1] + aS[:,-1]
    q_new [:,-1] = values - ( (zN[:,-1]-zS[:,-1])*aN[:,-1] )
    aN_new[:,-1] = np.zeros_like(aN[:,-1])
    # aE_new[:,-1] = np.zeros_like(aE[:,-1]); aW_new[:,-1] = np.zeros_like(aW[:,-1])
    

    newacell = (aP, aE, aW, aN_new, aS_new, q_new)

    return newacell

def outletNeumannBC2(
        acell, values, zcell
        ):
    """
    Modifies the coefficients such that the pipe outlet satisfies a Neumann BC,
    so for quantity x, enforces dx/dz(r,z=outlet) = f(r).

    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    values : array [N_r]
        Value at the inlet for the Neumann BC, so f(r)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( zP, zN, zn, zS, zs ) = zcell
    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); q_new = q.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); aP_new = aP.copy()

    aP_new[:,-1] = np.ones_like(aS[:,-1])
    aS_new[:,-1] = np.ones_like(aS[:,-1])
    q_new [:,-1] = values * ( (zP[:,-1]-zS[:,-1]) )
    aN_new[:,-1] = np.zeros_like(aN[:,-1])
    aE_new[:,-1] = np.zeros_like(aE[:,-1]); aW_new[:,-1] = np.zeros_like(aW[:,-1])
    

    newacell = (aP_new, aE_new, aW_new, aN_new, aS_new, q_new)

    return newacell

def applyBCs(
        acell, rcell, zcell,
        inletBC:str, inletvalues,
        outletBC:str, outletvalues,
        wallBC:str, wallvalues, rgridtype = "avoidr=0"
        ):
    """
    Wrapper function that applies all BCs of your choosing at once.
    
    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)
    inletBC : str
        Specify what kind of BC to apply at the inlet 
        ("Dirichlet"; "Neumann")
    inletvalues : array [N_r]
        Value at the inlet for the BC, so f(r)
    outletBC : str
        Specify what kind of BC to apply at the outlet 
        ("Dirichlet"; "Neumann")
    outletvalues : array [N_r]
        Value at the outlet for the BC, so f(r)
    wallBC : str
        Specify what kind of BC to apply at the wall 
        ("Dirichlet"; "Neumann")
    wallvalues : array [N_r]
        Value at the wall for the BC, so f(z)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    # wall
    match wallBC:
        case "Dirichlet":
            acell = wallDirichletBC(acell, wallvalues)
        case "Neumann":
            acell = wallNeumannBC(acell, wallvalues, rcell)
        case _:
            raise ValueError("Invalid wall BC name, must be 'Neumann' or 'Dirichlet'")
    # inlet
    match inletBC:
        case "Dirichlet":
            acell = inletDirichletBC(acell, inletvalues)
        case "Neumann":
            acell = inletNeumannBC(acell, inletvalues, zcell)
        case _:
            # raise ValueError("Invalid inlet BC name, must be 'Neumann' or 'Dirichlet'")
            print("hi")
    # outlet
    match outletBC:
        case "Dirichlet":
            acell = outletDirichletBC(acell, outletvalues)
        case "Neumann":
            acell = outletNeumannBC(acell, outletvalues, zcell)
        case _:
            raise ValueError("Invalid outlet BC name, must be 'Neumann' or 'Dirichlet'")
    # apply Neumann BC around r = 0 if necessary
    match rgridtype:
        case "avoidr=0":
            acell = axisNeumannBC(acell)
        case "withr=0":
            dummy = 0

    return acell

def applyBCs2(
        acell, rcell, zcell,
        inletBC:str, inletvalues,
        outletBC:str, outletvalues,
        wallBC:str, wallvalues, rgridtype = "avoidr=0"
        ):
    """
    Wrapper function that applies all BCs of your choosing at once.
    
    Params:
    acell : tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zE, ze, zW, zw)
    inletBC : str
        Specify what kind of BC to apply at the inlet 
        ("Dirichlet"; "Neumann")
    inletvalues : array [N_r]
        Value at the inlet for the BC, so f(r)
    outletBC : str
        Specify what kind of BC to apply at the outlet 
        ("Dirichlet"; "Neumann")
    outletvalues : array [N_r]
        Value at the outlet for the BC, so f(r)
    wallBC : str
        Specify what kind of BC to apply at the wall 
        ("Dirichlet"; "Neumann")
    wallvalues : array [N_r]
        Value at the wall for the BC, so f(z)

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Updated coefficients of the discretised problem at the 
        center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    # wall
    match wallBC:
        case "Dirichlet":
            acell = wallDirichletBC(acell, wallvalues)
        case "Neumann":
            acell = wallNeumannBC2(acell, wallvalues, rcell)
        case _:
            raise ValueError("Invalid wall BC name, must be 'Neumann' or 'Dirichlet'")
    # inlet
    match inletBC:
        case "Dirichlet":
            acell = inletDirichletBC(acell, inletvalues)
        case "Neumann":
            acell = inletNeumannBC2(acell, inletvalues, zcell)
        case _:
            # raise ValueError("Invalid inlet BC name, must be 'Neumann' or 'Dirichlet'")
            print("hi")
    # outlet
    match outletBC:
        case "Dirichlet":
            acell = outletDirichletBC(acell, outletvalues)
        case "Neumann":
            acell = outletNeumannBC2(acell, outletvalues, zcell)
        case _:
            raise ValueError("Invalid outlet BC name, must be 'Neumann' or 'Dirichlet'")
    match rgridtype:
        case "avoidr=0":
            # apply Neumann BC around r = 0 if r = 0 is not part of the grid
            acell = axisNeumannBC(acell)
        case "withr=0":
            donothing = True
        case _:
            raise ValueError("Invalid rgridtype, must be 'avoidr=0' or 'withr=0'")
    # apply Neumann BC at axis if necessary
    match rgridtype:
        case "avoidr=0":
            acell = axisNeumannBC(acell)
        case "withr=0":
            dummy = 0

    return acell

def linebylineNumPy(
        acell, previous_v, N_r, N_z, sweepdirection = "z"
        ):

    (aP, aE, aW, aN, aS, q) = acell
    solution = previous_v.copy()

    # solve line by line over sweep direction
    match sweepdirection:
        
        case "r": 
            # this sweep direction is broken. Do not use it
            raise ValueError("Sweep direction 'r' is broken, choose 'z' instead")
            for i in range(N_r):
                A = np.diag(aS[i,:-1], k=-1) + np.diag(aP[i,:], k=0) + np.diag(aN[i,1:], k=1)
                Q = q[i,:] - aE[i,:] * previous_v[(i+2),1:-1] - aW[i,:] * previous_v[i,1:-1]
                solution[i,1:-1] = np.linalg.solve(A,Q)

        case "z": 

            for i in range(N_z):
                A = np.diag(aW[:-1,i], k=-1) + np.diag(aP[:,i], k=0) + np.diag(aE[1:,i], k=1)
                Q = q[:,i] - aN[:,i] * previous_v[1:-1,(i+2)] - aS[:,i] * previous_v[1:-1,i]
                solution[1:-1,i] = np.linalg.solve(A,Q)

        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")

    return solution

def linebylineTDMA(
        acell, previous_v, N_r, N_z, sweepdirection = "r"
        ):

    (aP, aE, aW, aN, aS, q) = acell

    solution = previous_v.copy()
    # solve line by line over sweep direction
    match sweepdirection:
        
        case "r": 
            solution[0,   1:-1] = solution[1,1:-1]    # axis ghost row
            solution[-1,  1:-1] = solution[-2,1:-1]    # wall ghost row
            q_new = q + aE * solution[2:,1:-1] + aW * solution[:-2,1:-1]

            for i in range(N_r):
                # modify source term to take east and west neighbours
                q_new_i = q[i,:] + aE[i,:] * solution[i+2,1:-1] + aW[i,:] * solution[i,1:-1]
                solution[i+1,1:-1] = TDMAsolver( -aS[i,:], aP[i,:], -aN[i,:], q_new_i )

        case "z": 

            q_new = q + aN * previous_v[1:-1,2:] + aS * previous_v[1:-1,:-2]

            for i in range(N_z):
                # modify source term to take north and south neighbours
                q_new_i = q[:,i] + aN[:,i] * solution[1:-1,i+2] + aS[:,i] * solution[1:-1,i]
                solution[1:-1,i+1] = TDMAsolver( -aW[:,i], aP[:,i], -aE[:,i], q_new_i )

        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")

    return solution

def axialvelocityfrompressuregradient(dPdz, gz):

    return

def Nikuradse(rr, R): 
    """
    Nikuradse's formula for my Prandtl mixing length model.
    y = R - r in my case, as my radius goes from the center
    of the pipe to the wall, whereas y is defined as the 
    distance from the wall.
    """
    y = R - rr
    l = R * ( 0.14 - 0.08*(1-y/R)**2 - 0.06*(1-y/R)**4 )

    return l

def applyeddyviscosity(rr, v, w, mP, R, density = 1e3):
    """
    Applies eddy viscosity model and Prandtl mixing length model
    to compute "total" dynamic viscosity.
    """

    l = Nikuradse(rr, R)
    print(l.shape)
    dwdr = (w[2:  ,1:-1] - w[0:-2,1:-1])/(rr[2:  ,1:-1] - rr[0:-2,1:-1])
    dvdr = (v[2:  ,1:-1] - v[0:-2,1:-1])/(rr[2:  ,1:-1] - rr[0:-2,1:-1])

    S = np.sqrt((dwdr**2 + (dvdr - v[1:-1,1:-1]/rr[1:-1,1:-1])**2))
    S = np.abs(dwdr)
    print(S.shape)

    eddyviscosity = np.zeros_like(mP)
    print(mP.shape)
    print(eddyviscosity.shape)
    eddyviscosity[1:-1,1:-1] = l[1:-1,1:-1]**2 * S

    # copy edge values
    eddyviscosity[ 0,1:-1] = eddyviscosity[ 1,1:-1]
    eddyviscosity[-1,1:-1] = eddyviscosity[-2,1:-1]
    eddyviscosity[1:-1, 0] = eddyviscosity[1:-1, 1]
    eddyviscosity[1:-1,-1] = eddyviscosity[1:-1,-2]

    # at the center of the pipe, dw/dr = 0 because axisymmetry
    # eddyviscosity[rr<=0] = 0

    newviscosity = mP + eddyviscosity * density

    return newviscosity

def tdma_1d(a_w, a_p, a_e, q):
    """
    Solve a 1D tridiagonal system using the Thomas algorithm (TDMA).

    The system solved is:
        -a_W[i] * u[i-1] + a_P[i] * u[i] - a_E[i] * u[i+1] = q[i]

    Parameters
    ----------
    a_w : np.ndarray, shape (N,)
        West (sub-diagonal) coefficients. a_w[0] is unused (no west neighbour).
    a_p : np.ndarray, shape (N,)
        Central coefficients.
    a_e : np.ndarray, shape (N,)
        East (super-diagonal) coefficients. a_e[-1] is unused (no east neighbour).
    q   : np.ndarray, shape (N,)
        Right-hand side source terms.

    Returns
    -------
    u : np.ndarray, shape (N,)
        Solution vector.
    """
    N = len(a_p)
    alpha = np.zeros(N)   # modified central coefficients
    beta  = np.zeros(N)   # modified RHS

    # Forward sweep
    alpha[0] = a_p[0]
    beta[0]  = q[0]
    for i in range(1, N):
        factor   = a_w[i] / alpha[i - 1]
        alpha[i] = a_p[i] - factor * a_e[i - 1]
        beta[i]  = q[i]   + factor * beta[i - 1]

    # Back substitution
    u = np.zeros(N)
    u[-1] = beta[-1] / alpha[-1]
    for i in range(N - 2, -1, -1):
        u[i] = (beta[i] + a_e[i] * u[i + 1]) / alpha[i]

    return u

def tdma_2d(a_P, a_E, a_W, a_N, a_S, q_P,
            sweep='EW', n_sweeps=1):
    """
    2D line-by-line TDMA solver for the finite-volume equation:

        a_P * u_P = a_E * u_E + a_W * u_W + a_N * u_N + a_S * u_S + q_P

    which is rearranged to the standard form:

        -a_W * u_W + a_P * u_P - a_E * u_E = a_N * u_N + a_S * u_S + q_P  (EW sweep)
        -a_S * u_S + a_P * u_P - a_N * u_N = a_E * u_E + a_W * u_W + q_P  (NS sweep)

    Parameters
    ----------
    a_P : np.ndarray, shape (NY, NX)
        Central coefficients.
    a_E : np.ndarray, shape (NY, NX)
        East neighbour coefficients.
    a_W : np.ndarray, shape (NY, NX)
        West neighbour coefficients.
    a_N : np.ndarray, shape (NY, NX)
        North neighbour coefficients.
    a_S : np.ndarray, shape (NY, NX)
        South neighbour coefficients.
    q_P : np.ndarray, shape (NY, NX)
        Source terms.
    sweep : str, optional
        'EW' — sweep along rows (east-west lines, i.e. fix j, vary i).
        'NS' — sweep along columns (north-south lines, i.e. fix i, vary j).
        Default is 'EW'.
    n_sweeps : int, optional
        Number of full passes over all lines. More passes improve convergence
        when cross-direction coupling is strong. Default is 1.

    Returns
    -------
    u : np.ndarray, shape (NY, NX)
        Solution field.

    Notes
    -----
    Index convention:  u[j, i]
        j = 0  → south boundary,  j = NY-1 → north boundary
        i = 0  → west  boundary,  i = NX-1 → east  boundary
    Boundary coefficients (a_E at i=NX-1, a_W at i=0, etc.) should be zero,
    which is the natural result of a standard FV discretisation with boundary
    conditions already absorbed into a_P and q_P.
    """
    sweep = sweep.upper()
    if sweep not in ('EW', 'NS'):
        raise ValueError("sweep must be 'EW' or 'NS'.")

    NY, NX = a_P.shape
    u = np.zeros((NY, NX))

    for _ in range(n_sweeps):

        if sweep == 'EW':
            # ------------------------------------------------------------------
            # Sweep east-west: for each row j, solve a tridiagonal system in i.
            # Unknowns on the line  : u[j, 0], u[j, 1], ..., u[j, NX-1]
            # Cross-direction terms : a_N[j,i]*u[j+1,i] + a_S[j,i]*u[j-1,i]
            #   treated explicitly from the current iterate of u.
            # ------------------------------------------------------------------
            for j in range(NY):
                # Build the explicit cross-direction contribution
                rhs = q_P[j, :].copy()

                if j < NY - 1:          # north neighbour exists
                    rhs += a_N[j, :] * u[j + 1, :]
                if j > 0:               # south neighbour exists
                    rhs += a_S[j, :] * u[j - 1, :]

                # 1-D TDMA along the row
                # sub-diagonal  → a_W  (connection to west)
                # super-diagonal → a_E (connection to east)
                u[j, :] = tdma_1d(a_W[j, :], a_P[j, :], a_E[j, :], rhs)

        else:  # NS
            # ------------------------------------------------------------------
            # Sweep north-south: for each column i, solve a tridiagonal system
            # in j.
            # Unknowns on the line  : u[0, i], u[1, i], ..., u[NY-1, i]
            # Cross-direction terms : a_E[j,i]*u[j,i+1] + a_W[j,i]*u[j,i-1]
            # ------------------------------------------------------------------
            for i in range(NX):
                rhs = q_P[:, i].copy()

                if i < NX - 1:          # east neighbour exists
                    rhs += a_E[:, i] * u[:, i + 1]
                if i > 0:               # west neighbour exists
                    rhs += a_W[:, i] * u[:, i - 1]

                # sub-diagonal  → a_S  (connection to south, i.e. j-1)
                # super-diagonal → a_N (connection to north, i.e. j+1)
                u[:, i] = tdma_1d(a_S[:, i], a_P[:, i], a_N[:, i], rhs)

    return u