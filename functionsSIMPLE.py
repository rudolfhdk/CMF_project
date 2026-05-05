# imports
import numpy as np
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

def linebylineTDMA(
        acell, previous, N_r, N_z, sweepdirection = "r"
        ):

    (aP, aE, aW, aN, aS, q) = acell

    solution = previous.copy()
    # solve line by line over sweep direction
    match sweepdirection:
        
        case "r": 

            # modify source term to take east and west neighbours
            q_new = q - aE * previous - aW * previous

            for i in range(N_r):
                solution[i+1,:] = TDMAsolver( aS[i,:], aP[i,:], aN[i,:], q_new[i,:] )

        case "z": 

            # modify source term to take north and south neighbours
            q_new = q - aN * previous - aS * previous

            for i in range(N_z):
                solution[:,i+1] = TDMAsolver( aW[:,i], aP[:,i], aE[:,i], q_new[:,i] )

        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")

    return solution

def solve(acell, initial, N_r, N_z, sweepdirection = "r", maxiterations:int = 1000, convergence = 1e-4):

    new = initial
    residuals = []
    for i in range(maxiterations):
        old = new

        new = linebylineTDMA(acell, new, N_r, N_z, sweepdirection)

        residual = (np.max(np.abs(new-old)))
        residuals.append(residual)

        if residual < convergence:
            break

    return new

def uniformmesh(
        N_x, boundary_x, N_y, boundary_y
        ):
    """
    Generates a 2D rectangular mesh in cartesian coordinates.
    """
    dxI = boundary_x/(N_x)
    xI = np.linspace(-3*dxI/2, boundary_x+3*dxI/2, N_x+4)
    xi = np.linspace(-2*dxI, boundary_x+dxI, N_x + 4)

    dyJ = boundary_y/(N_y)
    yJ = np.linspace(-3*dyJ/2, boundary_y+3*dyJ/2, N_y+4)
    yj = np.linspace(-2*dyJ, boundary_y+dyJ, N_y + 4)
    
    xxI, yyJ = np.meshgrid(xI, yJ, sparse=False, indexing="ij")
    xxj, yyj = np.meshgrid(xI, yj, sparse = False, indexing = "ij")
    xxi, yyi = np.meshgrid(xi, yJ, sparse = False, indexing = "ij")

    packedpositions = (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj)

    return packedpositions

def diffusionconstantscartesian(packedpositions, mIJ):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    
    # I follow the notation of Versteeg, Malalasekera book on CFD

    # constants for u 
    Dw = mIJ[0:-2,1:-1] * ( (yj[2:  ]-yj[1:-1])[None,:] / (xi[1:-1]-xi[0:-2])[:,None] )

    De = mIJ[1:-1,1:-1] * ( (yj[2:  ]-yj[1:-1])[None,:] / (xi[2:  ]-xi[1:-1])[:,None] )

    Ds = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,0:-2] + mIJ[0:-2,0:-2])/4 * \
        ( (xI[1:-1]-xI[0:-2])[:,None] / (yJ[1:-1]-yJ[0:-2])[None,:] )
    
    Dn = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,2:  ] + mIJ[0:-2,2:  ])/4 * \
        ( (xI[1:-1]-xI[0:-2])[:,None] / (yJ[2:  ]-yJ[1:-1])[None,:] )

    # constants for v
    Es = mIJ[1:-1,0:-2] * ( (xi[2:  ]-xi[1:-1])[:,None] / (yj[1:-1]-yj[0:-2])[None,:] )

    En = mIJ[1:-1,1:-1] * ( (xi[2:  ]-xi[1:-1])[:,None] / (yj[2:  ]-yj[1:-1])[None,:] )

    Ew = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,0:-2] + mIJ[0:-2,0:-2])/4 * \
        ( (yJ[1:-1]-yJ[0:-2])[None,:] / (xI[1:-1]-xI[0:-2])[:,None] )
    
    Ee = (mIJ[1:-1,0:-2] + mIJ[1:-1,1:-1] + mIJ[2:  ,1:-1] + mIJ[2:  ,0:-2])/4 * \
        ( (yJ[1:-1]-yJ[0:-2])[None,:] / (xI[2:  ]-xI[1:-1])[:,None] )

    D = (Dw, De, Ds, Dn, Ew, Ee, Es, En)

    return D

def diffusionconstantscylindrical(packedpositions, mIJ):

    (rI, zJ, ri, zj, rrI, zzJ, rri, zzi, rrj, zzj) = packedpositions
    
    # I follow the notation of Versteeg, Malalasekera book on CFD

    # constants for u 
    Dw = mIJ[0:-2,1:-1] * (zj[2:  ]-zj[1:-1])[None,:] * ((rI[0:-2]) / ( ri[1:-1]-ri[0:-2] ) )[:,None]

    De = mIJ[1:-1,1:-1] * (zj[2:  ]-zj[1:-1])[None,:] * ((rI[1:-1]) / ( ri[2:  ]-ri[1:-1] ) )[:,None]

    Ds = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,0:-2] + mIJ[0:-2,0:-2])/4 * \
        ( 0.5*(rI[1:-1]**2-rI[0:-2]**2))[:,None] / (zJ[1:-1]-zJ[0:-2])[None,:] 

    Dn = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,2:  ] + mIJ[0:-2,2:  ])/4 * \
        ( 0.5*(rI[1:-1]**2-rI[0:-2]**2))[:,None] / (zJ[2:  ]-zJ[1:-1])[None,:]

    # constants for w
    Es = mIJ[1:-1,0:-2] * (0.5*(ri[2:  ]**2-ri[1:-1]**2))[:,None] / (zj[1:-1]-zj[0:-2])[None,:]

    En = mIJ[1:-1,1:-1] * (0.5*(ri[2:  ]**2-ri[1:-1]**2))[:,None] / (zj[2:  ]-zj[1:-1])[None,:]

    Ew = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,0:-2] + mIJ[0:-2,0:-2])/4 * \
        (zJ[1:-1]-zJ[0:-2])[None,:] * ((ri[1:-1]) / (rI[1:-1]-rI[0:-2]))[:,None]
    
    Ee = (mIJ[1:-1,0:-2] + mIJ[1:-1,1:-1] + mIJ[2:  ,1:-1] + mIJ[2:  ,0:-2])/4 * \
        (zJ[1:-1]-zJ[0:-2])[None,:] * ((ri[2:  ]) / (rI[2:  ]-rI[1:-1]))[:,None]

    D = (Dw, De, Ds, Dn, Ew, Ee, Es, En)

    return D

def convectionconstantscartesian(packedpositions, u, v, rho = 1e3):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions

    # I follow the notation of Versteeg, Malalasekera book on CFD

    # constants for u, density assumed constant
    Fw = rho * (u[1:-1,1:-1] + u[0:-2,1:-1])/2 * (yj[2:  ]-yj[1:-1])[None,:]
    Fe = rho * (u[2:  ,1:-1] + u[1:-1,1:-1])/2 * (yj[2:  ]-yj[1:-1])[None,:]
    Fs = rho * (v[1:-1,1:-1] + v[0:-2,1:-1])/2 * (xI[1:-1]-xI[0:-2])[:,None]
    Fn = rho * (v[1:-1,2:  ] + v[0:-2,2:  ])/2 * (xI[1:-1]-xI[0:-2])[:,None]

    # constants for v, density assumed constant
    Gw = rho * (u[1:-1,1:-1] + u[1:-1,0:-2])/2 * (yJ[1:-1]-yJ[0:-2])[None,:]
    Ge = rho * (u[2:  ,0:-2] + u[2:  ,1:-1])/2 * (yJ[1:-1]-yJ[0:-2])[None,:]
    Gs = rho * (v[1:-1,1:-1] + v[1:-1,0:-2])/2 * (xi[2:  ]-xi[1:-1])[:,None]
    Gn = rho * (v[1:-1,2:  ] + v[1:-1,1:-1])/2 * (xi[2:  ]-xi[1:-1])[:,None]

    F = (Fw, Fe, Fs, Fn, Gw, Ge, Gs, Gn)

    return F

def convectionconstantscylindrical(packedpositions, u, v, rho = 1e3):

    (rI, zJ, ri, zj, rrI, zzJ, rri, zzi, rrj, zzj) = packedpositions

    # I follow the notation of Versteeg, Malalasekera book on CFD

    # constants for u, density assumed constant
    Fw = rho * (u[1:-1,1:-1] + u[0:-2,1:-1])/2 * ((rI[0:-2])[:,None] * (zj[2:  ]-zj[1:-1])[None,:] )
    Fe = rho * (u[2:  ,1:-1] + u[1:-1,1:-1])/2 * ((rI[1:-1])[:,None] * (zj[2:  ]-zj[1:-1])[None,:] )
    Fs = rho * (v[1:-1,1:-1] + v[0:-2,1:-1])/2 * ( 0.5*(rI[2:  ]**2 - rI[1:-1]**2) )[:,None]
    Fn = rho * (v[1:-1,2:  ] + v[0:-2,2:  ])/2 * ( 0.5*(rI[2:  ]**2 - rI[1:-1]**2) )[:,None]
    
    # constants for v, density assumed constant
    Gw = rho * (u[1:-1,1:-1] + u[1:-1,0:-2])/2 * ((ri[1:-1])[:,None] * (zJ[1:-1]-zJ[0:-2])[None,:] )
    Ge = rho * (u[2:  ,0:-2] + u[2:  ,1:-1])/2 * ((ri[2:  ])[:,None] * (zJ[1:-1]-zJ[0:-2])[None,:] )
    Gs = rho * (v[1:-1,1:-1] + v[1:-1,0:-2])/2 * ( 0.5*(ri[2:  ]**2 - ri[1:-1]**2) )[:,None]
    Gn = rho * (v[1:-1,2:  ] + v[1:-1,1:-1])/2 * ( 0.5*(ri[2:  ]**2 - ri[1:-1]**2) )[:,None]

    F = (Fw, Fe, Fs, Fn, Gw, Ge, Gs, Gn)
    
    return F

def interiorcoefficientscartesian(
        packedpositions, F, D, qu, qv, p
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
    
    (AiJ, AIj) = faceareascartesian(packedpositions)
    (Fw, Fe, Fs, Fn, Gw, Ge, Gs, Gn) = F
    (Dw, De, Ds, Dn, Ew, Ee, Es, En) = D

    # calculating coefficients for every velocity component
    # upwind scheme used here
    aE = ( De + np.maximum(-Fe, 0 ))
    aW = ( Dw + np.maximum( Fw, 0 ))
    aN = ( Dn + np.maximum(-Fn, 0 ))
    aS = ( Ds + np.maximum( Fs, 0 ))        

    aP = (aE + aW + aN + aS) + (Fe - Fw + Fn - Fs)
    # adding source term due to pressure
    qu += (p[:-2,1:-1] - p[1:-1,1:-1]) * AiJ[1:-1,1:-1]
    a = (aP, aE, aW, aN, aS, qu)

    bE = ( Ee + np.maximum(-Ge, 0 ))
    bW = ( Ew + np.maximum( Gw, 0 ))
    bN = ( En + np.maximum(-Gn, 0 ))
    bS = ( Es + np.maximum( Gs, 0 ))   

    bP = (bE + bW + bN + bS) + (Ge - Gw + Gn - Gs)
    qv += (p[1:-1,:-2] - p[1:-1,1:-1]) * AIj[1:-1,1:-1]
    b = (bP, bE, bW, bN, bS, qv)

    return a, b

def interiorcoefficientscylindrical(
        F, D, qu, qw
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

    (Fw, Fe, Fs, Fn, Gw, Ge, Gs, Gn) = F
    (Dw, De, Ds, Dn, Ew, Ee, Es, En) = D

    # calculating coefficients for every velocity component
    # upwind scheme used here
    aE = ( De + np.maximum(-Fe, 0 ))
    aW = ( Dw + np.maximum( Fw, 0 ))
    aN = ( Dn + np.maximum(-Fn, 0 ))
    aS = ( Ds + np.maximum( Fs, 0 ))        

    aP = (aE + aW + aN + aS) + (Fe - Fw + Fn - Fs)

    a = (aP, aE, aW, aN, aS, qu)

    bE = ( Ee + np.maximum(-Ge, 0 ))
    bW = ( Ew + np.maximum( Gw, 0 ))
    bN = ( En + np.maximum(-Gn, 0 ))
    bS = ( Es + np.maximum( Gs, 0 ))   

    bP = (bE + bW + bN + bS) + (Ge - Gw + Gn - Gs)

    b = (bP, bE, bW, bN, bS, qw)

    return a, b

def inletDirichletBC(packedpositions, a, b, uin, vin):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # Dirichlet for u
    aPin = np.ones_like(aP[0])[None,:]
    aEin = np.zeros_like(aP[0])[None,:]; aWin = aEin.copy()
    aNin = aEin.copy(); aSin = aEin.copy()
    quin = uin * np.ones_like(aPin)

    # for now I will just force v = 0 
    bPin = np.ones_like(bP[0])[None,:]
    bEin = np.zeros_like(bP[0])[None,:]; bWin = bEin.copy()
    bNin = bEin.copy(); bSin = bEin.copy()
    qvin = vin * np.ones_like(bPin) # this is so the vin can be a scalar too

    # concatenate inlet to coefficients
    aPnew = np.concatenate( (aPin, aP) )
    aEnew = np.concatenate( (aEin, aE) ); aWnew = np.concatenate( (aWin, aW) )
    aNnew = np.concatenate( (aNin, aN) ); aSnew = np.concatenate( (aSin, aS) )
    qunew = np.concatenate( (quin, qu) )

    bPnew = np.concatenate( (bPin, bP) )
    bEnew = np.concatenate( (bEin, bE) ); bWnew = np.concatenate( (bWin, bW) )
    bNnew = np.concatenate( (bNin, bN) ); bSnew = np.concatenate( (bSin, bS) )
    qvnew = np.concatenate( (qvin, qv) )

    anew = (aPnew, aEnew, aWnew, aNnew, aSnew, qunew) 
    bnew = (bPnew, bEnew, bWnew, bNnew, bSnew, qvnew)

    return anew, bnew

def outletDirichletBC(packedpositions, a, b, uout, vout):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # Dirichlet for u
    aPout = np.ones_like(aP[0])[None,:]
    aEout = np.zeros_like(aP[0])[None,:]; aWout = aEout.copy()
    aNout = aEout.copy(); aSout = aEout.copy()
    quout = uout * np.ones_like(aPout)

    # for now I will just force v = 0 
    bPout = np.ones_like(bP[0])[None,:]
    bEout = np.zeros_like(bP[0])[None,:]; bWout = bEout.copy()
    bNout = bEout.copy(); bSout = bEout.copy()
    qvout = vout * np.ones_like(bPout) # this is so the vin can be a scalar too

    # concatenate inlet to coefficients
    aPnew = np.concatenate( (aP, aPout) )
    aEnew = np.concatenate( (aE, aEout) ); aWnew = np.concatenate( (aW, aWout) )
    aNnew = np.concatenate( (aN, aNout) ); aSnew = np.concatenate( (aS, aSout) )
    qunew = np.concatenate( (qu, quout) )

    bPnew = np.concatenate( (bP, bPout) )
    bEnew = np.concatenate( (bE, bEout) ); bWnew = np.concatenate( (bW, bWout) )
    bNnew = np.concatenate( (bN, bNout) ); bSnew = np.concatenate( (bS, bSout) )
    qvnew = np.concatenate( (qv, qvout) )

    anew = (aPnew, aEnew, aWnew, aNnew, aSnew, qunew) 
    bnew = (bPnew, bEnew, bWnew, bNnew, bSnew, qvnew)

    return anew, bnew

def lowerDirichletBC(packedpositions, a, b, uin, vin):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # Dirichlet for u
    aPin = np.ones_like(aP[:,0])[:,None]
    aEin = np.zeros_like(aP[:,0])[:,None]; aWin = aEin.copy()
    aNin = aEin.copy(); aSin = aEin.copy()
    quin = uin * np.ones_like(aPin)

    # for now I will just force v = 0 
    bPin = np.ones_like(bP[:,0])[:,None]
    bEin = np.zeros_like(bP[:,0])[:,None]; bWin = bEin.copy()
    bNin = bEin.copy(); bSin = bEin.copy()
    qvin = vin * np.ones_like(bPin) # this is so the vin can be a scalar too

    # concatenate inlet to coefficients
    aPnew = np.concatenate( (aPin, aP), axis = 1 )
    aEnew = np.concatenate( (aEin, aE), axis = 1 ); aWnew = np.concatenate( (aWin, aW), axis = 1 )
    aNnew = np.concatenate( (aNin, aN), axis = 1 ); aSnew = np.concatenate( (aSin, aS), axis = 1 )
    qunew = np.concatenate( (quin, qu), axis = 1 )

    bPnew = np.concatenate( (bPin, bP), axis = 1 )
    bEnew = np.concatenate( (bEin, bE), axis = 1 ); bWnew = np.concatenate( (bWin, bW), axis = 1 )
    bNnew = np.concatenate( (bNin, bN), axis = 1 ); bSnew = np.concatenate( (bSin, bS), axis = 1 )
    qvnew = np.concatenate( (qvin, qv), axis = 1 )

    anew = (aPnew, aEnew, aWnew, aNnew, aSnew, qunew) 
    bnew = (bPnew, bEnew, bWnew, bNnew, bSnew, qvnew)

    return anew, bnew

def upperDirichletBC(packedpositions, a, b, uout, vout):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # Dirichlet for u
    aPout = np.ones_like(aP[:,0])[:,None]
    aEout = np.zeros_like(aP[:,0])[:,None]; aWout = aEout.copy()
    aNout = aEout.copy(); aSout = aEout.copy()
    quout = uout * np.ones_like(aPout)

    # for now I will just force v = 0 
    bPout = np.ones_like(bP[:,0])[:,None]
    bEout = np.zeros_like(bP[:,0])[:,None]; bWout = bEout.copy()
    bNout = bEout.copy(); bSout = bEout.copy()
    qvout = vout * np.ones_like(bPout) # this is so the vin can be a scalar too

    # concatenate inlet to coefficients
    aPnew = np.concatenate( (aP, aPout), axis = 1 )
    aEnew = np.concatenate( (aE, aEout), axis = 1 ); aWnew = np.concatenate( (aW, aWout), axis = 1 )
    aNnew = np.concatenate( (aN, aNout), axis = 1 ); aSnew = np.concatenate( (aS, aSout), axis = 1 )
    qunew = np.concatenate( (qu, quout), axis = 1 )

    bPnew = np.concatenate( (bP, bPout), axis = 1 )
    bEnew = np.concatenate( (bE, bEout), axis = 1 ); bWnew = np.concatenate( (bW, bWout), axis = 1 )
    bNnew = np.concatenate( (bN, bNout), axis = 1 ); bSnew = np.concatenate( (bS, bSout), axis = 1 )
    qvnew = np.concatenate( (qv, qvout), axis = 1 )

    anew = (aPnew, aEnew, aWnew, aNnew, aSnew, qunew) 
    bnew = (bPnew, bEnew, bWnew, bNnew, bSnew, qvnew)

    return anew, bnew

def outletNeumannBC(packedpositions, a, b):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # Dirichlet for u
    aPout = np.ones_like(aP[0])[None,:]
    aWout = - aPout.copy()
    aEout = np.zeros_like(aP[0])[None,:]
    aNout = aEout.copy(); aSout = aEout.copy()
    quout = aEout.copy()

    # for now I will just force v = 0 
    bPout = np.ones_like(bP[0])[None,:]
    bWout = - bPout.copy()
    bEout = np.zeros_like(bP[0])[None,:]
    bNout = bEout.copy(); bSout = bEout.copy()
    qvout = bEout.copy()

    # concatenate inlet to coefficients
    aPnew = np.concatenate( (aP, aPout) )
    aEnew = np.concatenate( (aE, aEout) ); aWnew = np.concatenate( (aW, aWout) )
    aNnew = np.concatenate( (aN, aNout) ); aSnew = np.concatenate( (aS, aSout) )
    qunew = np.concatenate( (qu, quout) )

    bPnew = np.concatenate( (bP, bPout) )
    bEnew = np.concatenate( (bE, bEout) ); bWnew = np.concatenate( (bW, bWout) )
    bNnew = np.concatenate( (bN, bNout) ); bSnew = np.concatenate( (bS, bSout) )
    qvnew = np.concatenate( (qv, qvout) )

    anew = (aPnew, aEnew, aWnew, aNnew, aSnew, qunew) 
    bnew = (bPnew, bEnew, bWnew, bNnew, bSnew, qvnew)

    return anew, bnew

def correctionconstantscartesian(packedpositions, a, b, ):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # calculate face areas
    AiJ = np.ones(np.array(yyj.shape)-1) * (yj[1:  ] - yj[0:-1])[None,:]
    AIj = np.ones(np.array(xxi.shape)-1) * (xi[1:  ] - xi[0:-1])[:,None]
    
    # padding the edges because they're not going to be used anyway due to BC override later
    AiJ= np.pad(AiJ, (0,1), "edge")
    AIj= np.pad(AIj, (0,1), "edge")

    # calculate d-terms
    diJ = AiJ/aP
    dIj = AIj/bP

    cc = (AiJ, AIj, diJ, dIj) 
    
    return cc

def faceareascartesian(packedpositions):

    (rI, zJ, ri, zj, rrI, zzJ, rri, zzi, rrj, zzj) = packedpositions

    # calculate face areas
    AiJ = (zj[1:  ] - zj[0:-1])[None,:] * (rI[1:  ] + rI[0:-1])[:,None]/2
    AIj = np.ones(np.array(rri.shape)-1) * (ri[1:  ]**2 - ri[0:-1]**2)[:,None]/2

    AiJ= np.pad(AiJ, (0,1), "edge")
    AIj= np.pad(AIj, (0,1), "edge")

    A = (AiJ, AIj)

    return A

def correctionconstantscylindrical(packedpositions, a, b):

    (AiJ, AIj) = faceareascartesian(packedpositions)
    (aP, aE, aW, aN, aS, qu), (bP, bE, bW, bN, bS, qv) = a, b

    # calculate d-terms
    diJ = AiJ/aP
    dIj = AIj/bP

    cc = (AiJ, AIj, diJ, dIj) 

    return cc

def velocitycorrections(cc, u, v, p, alpha_u, alpha_v):

    (AiJ, AIj, diJ, dIj) = cc
    print(diJ.shape)
    print(dIj.shape)
    uc = diJ[0:-1,:] * ( p[0:-1,:] - p[1:  ,:] )
    vc = dIj[:,0:-1] * ( p[:,0:-1] - p[:,1:  ] )

    unew = (1-alpha_u) * u[1:  ,:] + alpha_u * uc
    vnew = (1-alpha_v) * v[:,1:  ] + alpha_v * vc

    newvelocities = (unew, vnew)
    
    return newvelocities

def pressurecoefficients(cc, u, v): 

    (AiJ, AIj, diJ, dIj) = cc

    cE = diJ[1:  ,0:-1] * AiJ[1:  ,0:-1]
    cW = diJ[0:-1,0:-1] * AiJ[0:-1,0:-1]
    cN = dIj[0:-1,1:  ] * AIj[0:-1,1:  ]
    cS = dIj[0:-1,0:-1] * AIj[0:-1,0:-1]
    cP = cE + cW + cN + cS

    # source term continuity equation
    qp = u[0:-1,0:-1] * AiJ[0:-1,0:-1] - u[1:  ,0:-1] * AiJ[1:  ,0:-1] + \
         v[0:-1,0:-1] * AIj[0:-1,0:-1] - v[0:-1,1:  ] * AIj[0:-1,1:  ]

    c = (cP, cE, cW, cN, cS, qp)

    return c

def pressurecorrection(cc, u, v, p, N_x, N_y, alpha_p, sweepdirection = "r", maxiterations = 1000, convergence = 1e-5):

    c = pressurecoefficients(cc, u, v)
    (cP, cE, cW, cN, cS, qp) = c

    pc = solve(c, p[0:-1,0:-1], N_x, N_y, sweepdirection, maxiterations, convergence)

    pnew = p.copy()
    pnew[0:-1,0:-1] = p[0:-1,0:-1] + alpha_p * pc

    return pnew