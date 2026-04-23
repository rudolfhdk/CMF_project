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
        N_r, boundary_r, N_z, boundary_z, rgridtype = "withr=0"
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
            r = np.linspace(-1*dr/2, boundary_r+dr, N_r+2)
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

def build_matrices(
        rcell: tuple, zcell: tuple, u, v, w, mP, m_ew, m_ns, g, P, rho = 1e3, rgridtype = "withr=0"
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
    u : array [1+N_r+1]x[1+N_z+1]
        Radial velocity at the center of each grid cell (including ghost cells)
    v : array [1+N_r+1]x[1+N_z+1]
        Angular velocity at the center of each grid cell (including ghost cells)
    w : array [1+N_r+1]x[1+N_z+1]
        Axial velocity at the center of each grid cell (including ghost cells)
    mP : array [N_r]x[N_z]
        Dynamic viscosity at the center each grid cell (excluding ghost cells)
    m_ew : array [N_r+1]x[N_z]
        Dynamic viscosity at the east-west faces between grid cells
    m_ns : array [N_r]x[N_z+1]
        Dynamic viscosity at the north-south faces between grid cells
    g : array 3x[N_r]x[N_z]
        Body force at the center of each grid cell (excluding ghost cells).
        Index 0 indicates the direction the body force acts in (gr, gtheta, gz)
    P : array [N_r+1]x[N_z+1]
        Pressure field at the locations of the faces (use staggered grid)
    rho : float (default: 1e3)
        Density of the liquid

    Returns:
    tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem for radial velocity u
        at the center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem for angular velocity v
        at the center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    tuple of arrays (6)x[N_r]x[N_z]
        Coefficients of the discretised problem for axial velocity w
        at the center of each grid cell (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( rP, rE, re, rW, rw ) = rcell
    ( zP, zN, zn, zS, zs ) = zcell

    # pressure interpolation for now
    Pe = ( P[2:  ,1:-1] + P[1:-1,1:-1] )/2
    Pw = ( P[1:-1,1:-1] + P[:-2 ,1:-1] )/2
    Pn = ( P[1:-1,2:  ] + P[1:-1,1:-1] )/2
    Ps = ( P[1:-1,1:-1] + P[1:-1, :-2] )/2

    # velocity for source terms
    uP = u[1:-1,1:-1]
    vP = v[1:-1,1:-1]
    wP = w[1:-1,1:-1]

    # interpolation for radial and axial velocities at convection faces
    ue = ( u[2:  ,1:-1] + u[1:-1,1:-1] )/2
    uw = ( u[1:-1,1:-1] + u[:-2 ,1:-1] )/2
    wn = ( w[1:-1,2:  ] + w[1:-1,1:-1] )/2
    ws = ( w[1:-1,1:-1] + w[1:-1, :-2] )/2

    # re-ordering viscosity for readability
    # (assumes staggered grid for viscosity mu)
    me = m_ew[1:,:]; mw = m_ew[:-1,:]
    mn = m_ns[:,1:]; ms = m_ns[:,:-1]

    # calculating convective fluxes 
    Fe = rho * (zn - zs) * (re * ue)
    Fw = rho * (zn - zs) * (rw * uw)
    Fn = rho * (re**2 - rw**2)/2 * wn
    Fs = rho * (re**2 - rw**2)/2 * ws

    # calculating diffusive fluxes
    De = (zn - zs)/(rE - rP) * me * re
    Dw = (zn - zs)/(rP - rW) * mw * rw
    Dn = (re**2 - rw**2)/2 * mn/(zN - zP)
    Ds = (re**2 - rw**2)/2 * ms/(zP - zS)    

    # calculating source terms
    q_u = -(Pe-Pw)/(re-rw) + rho * (vP**2/rP + g[0] - mP*uP/rP**2)
    q_v = rho * ( - (uP*vP)/rP + g[1] - mP*vP/rP**2 )
    q_w = -(Pn-Ps)/(zn-zs) + rho * g[2]

    # calculating coefficients for every velocity component
    # hybrid scheme used here
    aE = ( De + np.maximum(np.maximum(-Fe/2, np.zeros_like(Fe) ), (De-Fe/2)) )
    aW = ( Dw + np.maximum(np.maximum( Fw/2, np.zeros_like(Fw) ), (Dw+Fw/2)) )
    aN = ( Dn + np.maximum(np.maximum(-Fn/2, np.zeros_like(Fn) ), (Dn-Fn/2)) )
    aS = ( Ds + np.maximum(np.maximum( Fs/2, np.zeros_like(Fs) ), (Ds+Fs/2)) )

    match rgridtype:
        case "avoidr=0":
            aP = np.zeros_like(aN)
            q = np.zeros_like(aN)

            # at r = dr/2 we only have flux going eastward, not westward
            aW[0,:] = 0
            aP[0,:] = - (aN[0,:] + aS[0,:] + aE[0,:] + aW[0,:]) \
                + mP[0,:] * np.log(np.abs(re[0,:])) * (re[0,:]**2 - rw[0,:]**2)/2 * (zn[0,:] - zs[0,:])
            q[0,:] = g[0,:] * (re[0,:]**2 - rw[0,:]**2)/2 * (zn[0,:] - zs[0,:]) 

            # calculate the rest of the coefficients
            aP[1:,:] = - (aN[1:,:] + aS[1:,:] + aE[1:,:] + aW[1:,:]+Fn[1:,:]-Fs[1:,:]) \
                + mP[1:,:] * np.log(np.abs(re[1:,:]/rw[1:,:])) * (re[1:,:]**2 - rw[1:,:]**2)/2 * (zn[1:,:] - zs[1:,:])
            q[1:,:] = g[1:,:] * (re[1:,:]**2 - rw[1:,:]**2)/2 * (zn[1:,:] - zs[1:,:]) \
                # - mP[1:,:]* np.log(np.abs(re[1:,:]/rw[1:,:])) * (re[1:,:]**2-rw[1:,:]**2)/2 * (zn[1:,:]-zs[1:,:]) * vP[1:,:]

        case "withr=0":
            aP = np.zeros_like(aN)
            q = np.zeros_like(aN)

            # explicitly enforce v = 0 at r = 0
            aP[0,:] = 1
            aE[0,:] = 0; aW[0,:] = 0; aN[0,:] = 0; aS[0,:] = 0

            # calculate the rest of the coefficients
            aP[1:,:] = - (aN[1:,:] + aS[1:,:] + aE[1:,:] + aW[1:,:]+Fn[1:,:]-Fs[1:,:]) \
                + mP[1:,:] * np.log(np.abs(re[1:,:]/rw[1:,:])) * (re[1:,:]**2 - rw[1:,:]**2)/2 * (zn[1:,:] - zs[1:,:])
            q[1:,:] = g[1:,:] * (re[1:,:]**2 - rw[1:,:]**2)/2 * (zn[1:,:] - zs[1:,:]) \
                # - mP[1:,:]* np.log(np.abs(re[1:,:]/rw[1:,:])) * (re[1:,:]**2-rw[1:,:]**2)/2 * (zn[1:,:]-zs[1:,:]) * vP[1:,:]
            


    return (aP, aE, aW, aN, aS, q)

def axisNeumannBC(
        acell
        ):
    ( aP, aE, aW, aN, aS, q ) = acell

    aS_new = aS.copy(); aN_new = aN.copy(); aP_new = aP.copy()
    aW_new = aW.copy(); aE_new = aE.copy(); q_new = q.copy()
    
    aP_new[1,:] =  np.ones_like(aP[1,:])
    aE_new[1,:] = -np.ones_like(aE[1,:]); 
    aW_new[1,:] =  np.zeros_like(aW_new[1,:])
    aS_new[1,:] =  np.zeros_like(aN[1,:]); aS_new[1,:] = np.zeros_like(aS_new[1,:])
    q_new [1,:] =  0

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
    aN_new[-1,:] = np.zeros_like(aN[-1,:]); aS_new[-1,:] = np.zeros_like(aS[-1,:])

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

    aW_new[-1,:] = -1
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

    aP_new[:,0] = -np.ones_like(aS[:,0])
    aN_new[:,0] =  np.ones_like(aS[:,0])
    q_new [:,0] = values * ( (zN[:,0]-zP[:,0]) )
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
    aS_new[:,-1] = -np.ones_like(aS[:,-1])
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
            acell = wallNeumannBC2(acell, wallvalues, rcell)
        case _:
            raise ValueError("Invalid wall BC name, must be 'Neumann' or 'Dirichlet'")
    # inlet
    match inletBC:
        case "Dirichlet":
            acell = inletDirichletBC(acell, inletvalues)
        case "Neumann":
            acell = inletNeumannBC(acell, inletvalues, zcell)
        case _:
            raise ValueError("Invalid inlet BC name, must be 'Neumann' or 'Dirichlet'")
    # outlet
    match outletBC:
        case "Dirichlet":
            acell = outletDirichletBC(acell, outletvalues)
        case "Neumann":
            acell = outletNeumannBC(acell, outletvalues, zcell)
        case _:
            raise ValueError("Invalid outlet BC name, must be 'Neumann' or 'Dirichlet'")
    # apply Neumann BC around r = 0
    acell = axisNeumannBC(acell)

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
            raise ValueError("Invalid inlet BC name, must be 'Neumann' or 'Dirichlet'")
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
    
    return acell

def linebylineNumPy(
        acell, previous_v, N_r, N_z, sweepdirection = "r"
        ):

    (aP, aE, aW, aN, aS, q) = acell
    solution = previous_v.copy()

    # solve line by line over sweep direction
    match sweepdirection:
        
        case "r": 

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

            # modify source term to take east and west neighbours
            q_new = q - aE * previous_v[2:,1:-1] - aW * previous_v[:-2,1:-1]

            for i in range(N_r):
                solution[i,1:-1] = TDMAsolver( aS[i,:], aP[i,:], aN[i,:], q_new[i,:] )

        case "z": 

            # modify source term to take north and south neighbours
            q_new = q - aN * previous_v[1:-1,2:] - aS * previous_v[1:-1,:-2]

            for i in range(N_z):
                solution[1:-1,i] = TDMAsolver( aW[:,i], aP[:,i], aE[:,i], q_new[:,i] )

        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")

    return solution