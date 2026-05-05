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
def cartesianmesh(
        N_x, boundary_x, N_y, boundary_y
        ):
    """
    Generates a 2D rectangular mesh in cartesian coordinates.
    """
    dx = boundary_x/(N_x)
    x = np.linspace(-dx/2, boundary_x+dx/2, N_x+2)
    
    dy = boundary_y/(N_y)
    y = np.linspace(-dy/2, boundary_y+dy/2, N_y+2)
    
    xx, yy = np.meshgrid(x, y, sparse=False, indexing="ij")

    # re-ordering positions for legibility
    xP = xx[1:-1,1:-1]
    xE = xx[2:  ,1:-1]; xW = xx[ :-2,1:-1]
    # xN = xx[1:-1,2:  ]; xS = xx[1:-1, :-2]

    yP = yy[1:-1,1:-1]
    # yE = yy[2:  ,1:-1]; yW = yy[ :-2,1:-1]
    yN = yy[1:-1,2:  ]; yS = yy[1:-1, :-2]

    # calculate positions of faces
    # (positions given at center of cells W, P, E, etc.,
    # e.g., re is halfway between rE and rP)
    xe = ( xE + xP )/2; xw = ( xP + xW )/2
    yn = ( yN + yP )/2; ys = ( yP + yS )/2

    xcell = ( xP, xE, xe, xW, xw )
    ycell = ( yP, yN, yn, yS, ys )

    return xx, yy, xcell, ycell

def cylindricalmesh( 
        N_r, boundary_r, N_z, boundary_z, rgridtype = "interior"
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
        (zP, zN, zn, zS, zs)
    """
    match rgridtype:
        case "avoidr=0":
            # uniform grid, with ghost cells, avoiding r = 0
            dr = boundary_r/(N_r-1/2)
            # r = np.arange(-dr/2, boundary_r + 2*dr, dr)
            r = np.linspace(-1*dr/2, boundary_r+dr, N_r+2)
        case "withr=0":
            # uniform grid with ghost cells, cell centers at boundaries
            dr = boundary_r/(N_r-1)
            r = np.linspace(-dr, boundary_r+dr, N_r+2)
        case "interior":
            # uniform grid, west face p0 at r = 0, east face p-1 at r = R
            # includes ghost cells for proper face position calculation
            dr = boundary_r/(N_r)
            r = np.linspace(-dr/2, boundary_r+dr/2, N_r+2)

    if rgridtype == "interior":
        dz = boundary_z/(N_z)
        z = np.linspace(-dz/2, boundary_z+dz/2, N_z+2)
    else:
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

def convectionconstants_cartesian(xcell, ycell, u, v, rho = 1e3):
    """
    Params:
    xcell : tuple of arrays (5)x[N_x]x[N_y]
        Tuple of arrays of unit cell and neighbour x-positions.
        (xP, xE, xe, xW, xw)
    ycell : tuple of arrays (5)x[N_x]x[N_y]
        Tuple of arrays of unit cell and neighbour y-positions.
        (yP, yN, yn, yS, ys)
    
    Returns:
    F : tuple of arrays (4)x[N_r]x[N_z]
        Convective constants Ff at the faces f
        (Fe, Fw, Fn, Fs)
    """
    ( xP, xE, xe, xW, xw ) = xcell
    ( yP, yN, yn, yS, ys ) = ycell

    # interpolation for radial and axial velocities at convection faces
    ue = ( u[2:  ,1:-1] + u[1:-1,1:-1] )/2
    uw = ( u[1:-1,1:-1] + u[:-2 ,1:-1] )/2
    vn = ( v[1:-1,2:  ] + v[1:-1,1:-1] )/2
    vs = ( v[1:-1,1:-1] + v[1:-1, :-2] )/2

    # calculating convective fluxes 
    Fe = rho * (yn-ys) * ue
    Fw = rho * (yn-ys) * uw
    Fn = rho * (xe-xw) * vn
    Fs = rho * (xe-xw) * vs
    F = (Fe, Fw, Fn, Fs)

    return F

def convectionconstants_cylindrical(rcell, zcell, u, w, rho = 1e3):
    """
    Params:
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zN, zn, zS, zs)
    
    Returns:
    F : tuple of arrays (4)x[N_r]x[N_z]
        Convective constants Ff at the faces f
        (Fe, Fw, Fn, Fs)
    """
    ( rP, rE, re, rW, rw ) = rcell
    ( zP, zN, zn, zS, zs ) = zcell

    # interpolation for radial and axial velocities at convection faces
    ue = ( u[2:  ,1:-1] + u[1:-1,1:-1] )/2
    uw = ( u[1:-1,1:-1] + u[:-2 ,1:-1] )/2
    wn = ( w[1:-1,2:  ] + w[1:-1,1:-1] )/2
    ws = ( w[1:-1,1:-1] + w[1:-1, :-2] )/2

    # calculating convective fluxes 
    Fe = rho * (zn - zs) * (re * ue)
    Fw = rho * (zn - zs) * (rw * uw)
    Fn = rho * (re**2 - rw**2)/2 * wn
    Fs = rho * (re**2 - rw**2)/2 * ws
    F = (Fe, Fw, Fn, Fs)

    return F

def diffusionconstants_cartesian(xcell, ycell, m_ew, m_ns):
    """
    Params:
    xcell : tuple of arrays (5)x[N_x]x[N_y]
        Tuple of arrays of unit cell and neighbour x-positions.
        (xP, xE, xe, xW, xw)
    ycell : tuple of arrays (5)x[N_x]x[N_y]
        Tuple of arrays of unit cell and neighbour y-positions.
        (yP, yN, yn, yS, ys)
    m_ew : array [N_r+1]x[N_z]
        Dynamic viscosity at the east-west faces between grid cells
    m_ns : array [N_r]x[N_z+1]
        Dynamic viscosity at the north-south faces between grid cells

    Returns:
    D : tuple of arrays (4)x[N_r]x[N_z]
        Diffusive constants Df at the faces f
        (De, Dw, Dn, Ds)
    """
    ( xP, xE, xe, xW, xw ) = xcell
    ( yP, yN, yn, yS, ys ) = ycell

    # re-ordering viscosity for readability
    # (assumes staggered grid for viscosity mu)
    me = m_ew[1:,:]; mw = m_ew[:-1,:]
    mn = m_ns[:,1:]; ms = m_ns[:,:-1]

    # calculating diffusive fluxes
    De = (yn - ys)/(xE - xP) * me
    Dw = (yn - ys)/(xP - xW) * mw
    Dn = (xe - xw) * mn/(yN - yP)
    Ds = (xe - xw) * ms/(yP - yS)
    D = (De, Dw, Dn, Ds)

    return D

def diffusionconstants_cylindrical(rcell, zcell, m_ew, m_ns):
    """
    Params:
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zN, zn, zS, zs)
    m_ew : array [N_r+1]x[N_z]
        Dynamic viscosity at the east-west faces between grid cells
    m_ns : array [N_r]x[N_z+1]
        Dynamic viscosity at the north-south faces between grid cells

    Returns:
    D : tuple of arrays (4)x[N_r]x[N_z]
        Diffusive constants Df at the faces f
        (De, Dw, Dn, Ds)
    """
    ( rP, rE, re, rW, rw ) = rcell
    ( zP, zN, zn, zS, zs ) = zcell

    # re-ordering viscosity for readability
    # (assumes staggered grid for viscosity mu)
    me = m_ew[1:,:]; mw = m_ew[:-1,:]
    mn = m_ns[:,1:]; ms = m_ns[:,:-1]

    # calculating diffusive fluxes
    De = (zn - zs)/(rE - rP) * me * re
    Dw = (zn - zs)/(rP - rW) * mw * rw
    Dn = (re**2 - rw**2)/2 * mn/(zN - zP)
    Ds = (re**2 - rw**2)/2 * ms/(zP - zS)
    D = (De, Dw, Dn, Ds)

    return D

def sourceterms_cartesian(xcell, ycell, g, P, rho = 1e3):
    """
    Calculates the source term for each of the velocity components,
    when using a cartesian coordinate system. 
    
    Params:
    xcell : tuple of arrays (5)x[N_x]x[N_y]
        Tuple of arrays of unit cell and neighbour x-positions.
        (xP, xE, xe, xW, xw)
    ycell : tuple of arrays (5)x[N_x]x[N_y]
        Tuple of arrays of unit cell and neighbour y-positions.
        (yP, yN, yn, yS, ys)
    g : array [2]x[N_x]x[N_y]
        Body force at the center of each grid cell (excluding ghost cells).
        First index indicates the direction the body force acts in (gx, gy)
    P : array [1+N_x+1]x[1+N_y+1]
        Pressure field at the cell centers
    rho : float (default: 1e3)
        Density of the liquid

    Returns:
    q : array [2]x[N_x]x[N_y]
        Source terms for the velocity components (u,v)
        [q_u, q_v]
    """
    
    ( xP, xE, xe, xW, xw ) = xcell
    ( yP, yN, yn, yS, ys ) = ycell
    V = (xe-xw)*(yn-ys)

    # pressure interpolation for now
    Pe = ( P[2:  ,1:-1] + P[1:-1,1:-1] )/2
    Pw = ( P[1:-1,1:-1] + P[:-2 ,1:-1] )/2
    Pn = ( P[1:-1,2:  ] + P[1:-1,1:-1] )/2
    Ps = ( P[1:-1,1:-1] + P[1:-1, :-2] )/2

    # calculating source terms
    q_u = V * ( -(Pe-Pw)/(xe-xw) + rho * g[0] )
    q_v = V * ( -(Pn-Ps)/(yn-ys) + rho * g[1] )
    q = np.stack([q_u, q_v])

    return q

def sourceterms_cylindrical(rcell, zcell, u, v, w, mP, g, P, rho = 1e3):
    """
    Calculates the source term for each of the velocity components,
    when using a cylindrical coordinate system. 

    Params:
    rcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour r-positions.
        (rP, rE, re, rW, rw)
    zcell : tuple of arrays (5)x[N_r]x[N_z]
        Tuple of arrays of unit cell and neighbour z-positions.
        (zP, zN, zn, zS, zs)
    u : array [1+N_r+1]x[1+N_z+1]
        Radial velocity at the center of each grid cell (including ghost cells)
    v : array [1+N_r+1]x[1+N_z+1]
        Angular velocity at the center of each grid cell (including ghost cells)
    w : array [1+N_r+1]x[1+N_z+1]
        Axial velocity at the center of each grid cell (including ghost cells)
    mP : array [N_r]x[N_z]
        Dynamic viscosity at the center each grid cell (excluding ghost cells)
    g : array 3x[N_r]x[N_z]
        Body force at the center of each grid cell (excluding ghost cells).
        Index 0 indicates the direction the body force acts in (gr, gtheta, gz)
    P : array [1+N_r+1]x[1+N_z+1]
        Pressure field at the cell centers (for now)
    rho : float (default: 1e3)
        Density of the liquid

    Returns:
    q : array [3]x[N_r]x[N_z]
        Source terms for the velocity components (u,v,w)
        [q_u, q_v, q_w]
    """
    
    ( rP, rE, re, rW, rw ) = rcell
    ( zP, zN, zn, zS, zs ) = zcell
    V = (zn-zs)*(re**2-rw**2)/2

    # pressure interpolation for now
    Pe = ( P[2:  ,1:-1] + P[1:-1,1:-1] )/2
    Pw = ( P[1:-1,1:-1] + P[:-2 ,1:-1] )/2
    Pn = ( P[1:-1,2:  ] + P[1:-1,1:-1] )/2
    Ps = ( P[1:-1,1:-1] + P[1:-1, :-2] )/2

    # velocity for source terms
    uP = u[1:-1,1:-1]
    vP = v[1:-1,1:-1]
    wP = w[1:-1,1:-1]

    # calculating source terms
    q_u = np.zeros_like(rP); q_v = np.zeros_like(rP)
    # source terms u,v must be 0 at r = 0 to avoid blowing up
    q_u[0,:] = 0; q_v[0,:] = 0
    q_u[1:,:] = -(Pe[1:,:]-Pw[1:,:])/(re[1:,:]-rw[1:,:]) \
        + rho * (vP[1:,:]**2/rP[1:,:] + g[0][1:,:] - mP[1:,:]*uP[1:,:]/rP[1:,:]**2)
    q_v[1:,:] = rho * ( -(uP[1:,:]*vP[1:,:])/rP[1:,:] + g[1][1:,:] \
                       - mP[1:,:]*vP[1:,:]/rP[1:,:]**2 )
    q_w = -(Pn-Ps)/(zn-zs) + rho * g[2]
    # multiply by the volume
    q_u *= V; q_v *= V; q_w *= V

    q = np.stack([q_u, q_v, q_w])

    return q

def calculate_coefficients(
        F, D, q
        ):
    """
    Calculates the finite volume coefficients for a quantity

    Params:
    F : tuple of arrays (4)x[N_r]x[N_z]
        Convective constants Ff at the faces f
        (Fe, Fw, Fn, Fs)
    D : tuple of arrays (4)x[N_r]x[N_z]
        Diffusive constants Df at the faces f
        (De, Dw, Dn, Ds)

    Returns:
    tuple of arrays (q)x[N_r]x[N_z]
        Finite volume coefficients at the center of each grid cell 
        (excluding ghost cells)
        (aP, aE, aW, aN, aS, q)
    """

    ( Fe, Fw, Fn, Fs ) = F
    ( De, Dw, Dn, Ds ) = D

    # calculating coefficients for every velocity component
    # upwind scheme used here
    aE = ( De + np.maximum(-Fe, np.zeros_like(Fe) ))
    aW = ( Dw + np.maximum( Fw, np.zeros_like(Fw) ))
    aN = ( Dn + np.maximum(-Fn, np.zeros_like(Fn) ))
    aS = ( Ds + np.maximum( Fs, np.zeros_like(Fs) ))        

    aP = (aE + aW + aN + aS) + (Fe - Fw + Fn - Fs)

    return (aP, aE, aW, aN, aS, q)

# Boundary conditions
def Dirichletwestface(
        rcell, acell, F, D, index, values
        ):
    
    ( rP, rE, re, rW, rw ) = rcell
    ( aP, aE, aW, aN, aS, q ) = acell
    ( Fe, Fw, Fn, Fs ) = F
    ( De, Dw, Dn, Ds ) = D

    # modify the coefficients like in Versteeg
    sP = -( Dw[index,:] * ((rP-rW)/(rP-rw))[index,:] + np.maximum(Fw[index,:], np.zeros_like(Fw[index,:])) )
    sU = -sP * values
    aW[index,:] = 0
    aP[index,:] = (aE + aW + aN + aS)[index,:] + (Fe - Fw + Fn - Fs)[index,:] - sP
    for i in range(q.shape[0]):
        q[i,index,:] += sU

    return (aP, aE, aW, aN, aS, q)

def Dirichleteastface(
        rcell, acell, F, D, index, values
        ):
    
    ( rP, rE, re, rW, rw ) = rcell
    ( aP, aE, aW, aN, aS, q ) = acell
    ( Fe, Fw, Fn, Fs ) = F
    ( De, Dw, Dn, Ds ) = D

    # modify the coefficients like in Versteeg
    sP = -( De[index,:] * ((rE-rP)/(re-rP))[index,:] + np.maximum(-Fe[index,:], np.zeros_like(Fe[index,:])) )
    sU = -sP * values
    aE[index,:] = 0
    aP[index,:] = (aE + aW + aN + aS)[index,:] + (Fe - Fw + Fn - Fs)[index,:] - sP
    for i in range(q.shape[0]):
        q[i,index,:] += sU

    return (aP, aE, aW, aN, aS, q)

def Dirichletsouthface(
        zcell, acell, F, D, index, values
        ):
    
    ( zP, zN, zn, zS, zs ) = zcell
    ( aP, aE, aW, aN, aS, q ) = acell
    ( Fe, Fw, Fn, Fs ) = F
    ( De, Dw, Dn, Ds ) = D

    # modify the coefficients like in Versteeg
    sP = -( Ds[index,:] * ((zP-zS)/(zP-zs))[index,:] + np.maximum(Fs[index,:], np.zeros_like(Fs[index,:])) )
    sU = -sP * values
    aS[index,:] = 0
    aP[index,:] = (aE + aW + aN + aS)[index,:] + (Fe - Fw + Fn - Fs)[index,:] - sP
    for i in range(q.shape[0]):
        q[i,index,:] += sU

    return (aP, aE, aW, aN, aS, q)

def Dirichletnorthface(
        zcell, acell, F, D, index, values
        ):
    
    ( zP, zN, zn, zS, zs ) = zcell
    ( aP, aE, aW, aN, aS, q ) = acell
    ( Fe, Fw, Fn, Fs ) = F
    ( De, Dw, Dn, Ds ) = D

    # modify the coefficients like in Versteeg
    sP = -( Dn[index,:] * ((zN-zP)/(zn-zP))[index,:] + np.maximum(-Fn[index,:], np.zeros_like(Fn[index,:])) )
    sU = -sP * values
    aN[index,:] = 0
    aP[index,:] = (aE + aW + aN + aS)[index,:] + (Fe - Fw + Fn - Fs)[index,:] - sP
    for i in range(q.shape[0]):
        q[i,index,:] += sU

    return (aP, aE, aW, aN, aS, q)

def zerovelocityatr0(
        rcell, acell, F, D
        ):

    (aP, aE, aW, aN, aS, q) = Dirichletwestface(rcell, acell, F, D, 0, 0)

    return (aP, aE, aW, aN, aS, q)

def zerovelocityatrR(
        rcell, acell, F, D
        ):

    (aP, aE, aW, aN, aS, q) = Dirichletwestface(rcell, acell, F, D, -1, 0)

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
        (zP, zN, zn, zS, zs)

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
        (zP, zN, zn, zS, zs)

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
        (zP, zN, zn, zS, zs)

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
        (zP, zN, zn, zS, zs)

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
        (zP, zN, zn, zS, zs)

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
        (zP, zN, zn, zS, zs)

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
        (zP, zN, zn, zS, zs)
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
        (zP, zN, zn, zS, zs)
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
                solution[i+1,1:-1] = TDMAsolver( aS[i,:], aP[i,:], aN[i,:], q_new[i,:] )

        case "z": 

            # modify source term to take north and south neighbours
            q_new = q - aN * previous_v[1:-1,2:] - aS * previous_v[1:-1,:-2]

            for i in range(N_z):
                solution[1:-1,i+1] = TDMAsolver( aW[:,i], aP[:,i], aE[:,i], q_new[:,i] )

        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")

    return solution

def buildCartesianproblem(
        N_x, boundary_x, N_y, boundary_y, u, v, m_ew, m_ns, g, P, rho = 1e3
        ):
    
    xx, yy, xcell, ycell = cartesianmesh(N_x, boundary_x, N_y, boundary_y)

    # calculate C/D constants and source terms
    F = convectionconstants_cartesian(xcell, ycell, u, v, rho)
    D = diffusionconstants_cartesian(xcell, ycell, m_ew, m_ns)
    q = sourceterms_cartesian(xcell, ycell, g, P, rho)

    # build coefficients
    acell = calculate_coefficients(F, D, q)

    return xx, yy, xcell, ycell, acell, F, D 