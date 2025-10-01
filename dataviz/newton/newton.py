import numpy as np
import seaborn as sns
from itertools import product
from typing import Iterable, Tuple
from .constants import CONSTANTS

#######
#
#    NEWTON-RAPHSON METHOD IMPLEMENTATION
#
########################################################################

def nr_step(P, x):
    return x - P.f(x)/P.fprime(x)
def nr_iter(P, x, N):
    Y = x.copy()
    for i in range(N):
        Y = nr_step(P, Y)
    return Y



#######
#
#    FUNCTIONS TO ANALYZE WITH THE NEWTON-RAPHSON METHOD
#
########################################################################

# Demo function with real roots
def demo_f(x):
    return 2*x**3 + 5*x**2 - 14*x - 2
def demo_fprime(x):
    return 6*x**2 + 10*x - 14

# Demo function with real and complex roots
def demo_fz(z):
    return z**5 + z**2 - z + 1
def demo_fzprime(z):
    return 5*z**4 + 2*z - 1



#######
#
#    NEWTON-RAPHSON INTRO
#
########################################################################

def get_tangent_line(P, x):
    m = P.fprime(x)
    b = P.f(x) - m*x
    return m, b



#######
#
#    NEWTON-FRACTAL INTRODUCTION
#
########################################################################

def get_starting_grid(N, grid_lim_x, grid_lim_y):
    X = np.meshgrid(np.linspace(*grid_lim_x, N), np.linspace(*grid_lim_y, N))
    X = X[0].flatten() + X[1].flatten()*1j
    return X



#######
#
#    NEWTON-FRACTAL COLORING
#
########################################################################

def closest_roots(X, roots):
    '''Get index of closest root for each point in X.'''
    a = np.asarray(roots) - np.asarray(X)
    return np.asarray([np.argmin(np.abs(i)) for i in a])

def get_nr_colors(P, X, cmap=None):
    '''Get colors according to closest roots.'''
    if cmap is None:
        cmap = CONSTANTS.CMAP
    colors = cmap(closest_roots(X, P.roots())/(P.coeff_().size-1))
    return colors



#######
#
#    OTHER FUNCTIONS
#
########################################################################

def get_nr_grid_lims(P, padding=0.15):
    '''Get grid limits for plotting the Newton-Raphson fractal.'''
    roots = P.roots()
    lim = np.max((np.abs(roots.real), np.abs(roots.imag))) * (1 + padding)
    return tuple((-lim, lim))

def get_nr_zoom_corners(grid_lims_s, grid_lims_e, n=50):
    '''
    Build corner coordinates for a zoom animation by linearly
    interpolating between a START and END axis-aligned box.

    This is used to generate the per-frame corners when zooming into a
    grid. We take the four corners of `grid_lims_s` and `grid_lims_e`,
    and linearly interpolate each corner in (x, y) over `n` frames.

    Parameters
    ----------
    grid_lims_s : numpy.ndarray of shape (2, 2)
        Start grid limits ((xmin, xmax), (ymin, ymax)).
    grid_lims_e : numpy.ndarray of shape (2, 2)
        End grid limits ((xmin, xmax), (ymin, ymax)).
    n : int, default 50
        Number of frames (samples) along the interpolation.

    Returns
    -------
    c_coords : np.ndarray, shape (n, 4, 2)
        For each frame i, the 4 box corners as (x, y) in the order:
          0: (xmin, ymin)
          1: (xmin, ymax)
          2: (xmax, ymin)
          3: (xmax, ymax)
        Interpolated linearly from start to end.
    '''
    c_s = np.asarray(list(product(*grid_lims_s)))
    c_e = np.asarray(list(product(*grid_lims_e)))
    return np.linspace(c_s, c_e, n)

def get_nr_box_limits(c_coords):
    '''
    Convert a set of box corner coordinates to axis limits for plotting.
    
    Parameters
    ----------
    c_coords : np.ndarray, shape (n, 4, 2)
        Box corner coordinates for each frame.

    Returns
    -------
    grid_lims : tuple
        Box limits for plotting.
    '''
    c1, c2 = c_coords[:, 0], c_coords[:, 3]
    return tuple(zip(zip(c1[:, 0], c2[:, 0]), zip(c1[:, 1], c2[:, 1])))