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
            q_new = q - aE * previous[3:  ,2:-1] - aW * previous[2:-1,2:-1]
            print(q_new.shape)
            print(aP.shape)
            print(aS.shape)
            print(N_r)

            for i in range(N_r):
                solution[i,2:-1] = TDMAsolver( aS[i,:], aP[i,:], aN[i,:], q_new[i,:] )

        case "z": 

            # modify source term to take north and south neighbours
            q_new = q - aN * previous[2:-1,3:  ] - aS * previous[2:-1,2:-1]

            for i in range(N_z):
                solution[2:-1,i] = TDMAsolver( aW[:,i], aP[:,i], aE[:,i], q_new[:,i] )

        case _:
            raise ValueError("sweepdirection must be 'r' or 'z'")

    return solution

def uniformmesh(
        N_x, boundary_x, N_y, boundary_y
        ):
    """
    Generates a 2D rectangular mesh in cartesian coordinates.
    """
    dxI = boundary_x/(N_x)
    xI = np.linspace(-dxI/2, boundary_x+3*dxI/2, N_x+3)
    xi = np.linspace(-dxI, boundary_x+dxI, N_x + 3)

    dyJ = boundary_y/(N_y)
    yJ = np.linspace(-dyJ/2, boundary_y+3*dyJ/2, N_y+3)
    yj = np.linspace(-dyJ, boundary_y+dyJ, N_y + 3)
    
    xxI, yyJ = np.meshgrid(xI, yJ, sparse=False, indexing="ij")
    xxj, yyj = np.meshgrid(xI, yj, sparse = False, indexing = "ij")
    xxi, yyi = np.meshgrid(xi, yJ, sparse = False, indexing = "ij")

    return (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj)

def diffusionconstantscartesian(packedpositions, mIJ):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    
    # I follow the notation of Versteeg, Malalasekera book on CFD

    # constants for u 
    Dw = mIJ[0:-2,1:-1] * ( (yj[2:  ]-yj[1:-1])[None,:] / (xi[1:-1]-xi[0:-2])[:,None] )

    De = mIJ[1:-1,1:-1] * ( (yj[2:  ]-yj[1:-1])[None,:] / (xi[2:  ]-xi[1:-1])[:,None] )

    Ds = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,0:-2] + mIJ[0:-2,0:-2])/4 * \
        ( (xI[2:  ]-xI[1:-1])[:,None] / (yJ[1:-1]-yJ[0:-2])[None,:] )
    
    Dn = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,2:  ] + mIJ[0:-2,2:  ])/4 * \
        ( (xI[2:  ]-xI[1:-1])[:,None] / (yJ[2:  ]-yJ[1:-1])[None,:] )

    # constants for v
    Es = mIJ[1:-1,0:-2] * ( (xi[2:  ]-xi[1:-1])[:,None] / (yj[1:-1]-yj[0:-2])[None,:] )

    En = mIJ[1:-1,1:-1] * ( (xi[2:  ]-xi[1:-1])[:,None] / (yj[2:  ]-yj[1:-1])[None,:] )

    Ew = (mIJ[0:-2,1:-1] + mIJ[1:-1,1:-1] + mIJ[1:-1,0:-2] + mIJ[0:-2,0:-2])/4 * \
        ( (yJ[1:-1]-yJ[0:-2])[None,:] / (xI[1:-1]-xI[0:-2])[:,None] )
    
    Ee = (mIJ[1:-1,0:-2] + mIJ[1:-1,1:-1] + mIJ[2:  ,1:-1] + mIJ[2:  ,0:-2])/4 * \
        ( (yJ[1:-1]-yJ[0:-2])[None,:] / (xI[2:  ]-xI[1:-1])[:,None] )

    return (Dw, De, Ds, Dn, Ew, Ee, Es, En)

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

    return (Dw, De, Ds, Dn, Ew, Ee, Es, En)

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

    return (Fw, Fe, Fs, Fn, Gw, Ge, Gs, Gn)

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

    return (Fw, Fe, Fs, Fn, Gw, Ge, Gs, Gn)

def calculatecoefficients(
        F, D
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
    aE = ( De + np.maximum(-Fe, np.zeros_like(Fe) ))
    aW = ( Dw + np.maximum( Fw, np.zeros_like(Fw) ))
    aN = ( Dn + np.maximum(-Fn, np.zeros_like(Fn) ))
    aS = ( Ds + np.maximum( Fs, np.zeros_like(Fs) ))        

    aP = (aE + aW + aN + aS) + (Fe - Fw + Fn - Fs)

    bE = ( Ee + np.maximum(-Ge, np.zeros_like(Ge) ))
    bW = ( Ew + np.maximum( Gw, np.zeros_like(Gw) ))
    bN = ( En + np.maximum(-Gn, np.zeros_like(Gn) ))
    bS = ( Es + np.maximum( Gs, np.zeros_like(Gs) ))   

    bP = (bE + bW + bN + bS) + (Ge - Gw + Gn - Gs)

    return (aP, aE, aW, aN, aS), (bP, bE, bW, bN, bS)

def correctionconstantscartesian(packedpositions, a, b, ):

    (xI, yJ, xi, yj, xxI, yyJ, xxi, yyi, xxj, yyj) = packedpositions
    (aP, aE, aW, aN, aS), (bP, bE, bW, bN, bS) = a, b

    # calculate face areas
    AiJ = np.ones(np.array(yyj.shape)-2) * (yj[2:  ] - yj[1:-1])[None,:]
    AIj = np.ones(np.array(xxi.shape)-2) * (xi[2:  ] - xi[1:-1])[:,None]

    # calculate d-terms
    diJ = AiJ/aP
    dIj = AIj/bP

    return (AiJ, AIj, diJ, dIj)

def correctionconstantscylindrical(packedpositions, a, b):

    (rI, zJ, ri, zj, rrI, zzJ, rri, zzi, rrj, zzj) = packedpositions
    (aP, aE, aW, aN, aS), (bP, bE, bW, bN, bS) = a, b

    # calculate face areas
    AiJ = (zj[2:  ] - zj[1:-1])[None,:] * (rI[1:-1] + rI[0:-2])[:,None]/2
    AIj = np.ones(np.array(rri.shape)-2) * (ri[2:  ]**2 - ri[1:-1]**2)[:,None]/2

    # calculate d-terms
    diJ = AiJ/aP
    dIj = AIj/bP

    return (AiJ, AIj, diJ, dIj)

def velocitycorrections(cc, u, v, p, alpha_u, alpha_v):

    (AiJ, AIj, diJ, dIj) = cc
    print(diJ.shape)
    print(dIj.shape)
    uc = diJ * ( p[0:-2,1:-1] - p[1:-1,1:-1] )
    vc = dIj * ( p[1:-1,0:-2] - p[1:-1,1:-1] )

    unew = (1-alpha_u) * u[1:-1,1:-1] + alpha_u * uc
    vnew = (1-alpha_v) * v[1:-1,1:-1] + alpha_v * vc

    return (unew, vnew)

def pressurecoefficients(cc, u, v): 

    (AiJ, AIj, diJ, dIj) = cc

    cE = diJ[1:  ,:-1] * AiJ[1:  ,:-1]
    cW = diJ[:-1,:-1] * AiJ[:-1,:-1]
    cN = dIj[:-1,1:  ] * AIj[:-1,1:  ]
    cS = dIj[:-1,:-1] * AIj[:-1,:-1]
    cP = cE + cW + cN + cS

    # source term continuity equation
    qP = u[2:-1,2:-1] * AiJ[:-1,:-1] - u[3:  ,2:-1] * AiJ[1:,:-1] + \
         v[2:-1,2:-1] * AIj[:-1,:-1] - v[2:-1,3:  ] * AIj[:-1,1:]

    return (cP, cE, cW, cN, cS, qP)

def pressurecorrection(cc, u, v, p, N_x, N_y, alpha_p):

    c = pressurecoefficients(cc, u, v)
    (cP, cE, cW, cN, cS, qP) = c

    pc = linebylineTDMA(c, p, N_x, N_y)

    pnew = p + alpha_p * pc

    return pnew