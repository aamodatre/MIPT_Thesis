# from qudit_cliff_group import *
from qudit_basic import *
import numpy as np


def cliff(d,n):
    return (d ** (2*n)) * (d ** (n ** 2)) * np.prod([d ** (2*j) - 1 for j in range(1, n +1)])

def sym(d,n):
    return (d ** (n ** 2)) * np.prod([d ** (2*j) - 1 for j in range(1, n +1)])

def qudit_ops(d):

    w = np.exp(2 * np.pi * 1j / d)
    x = np.diag(np.ones(d-1, dtype = np.float32), -1)
    x[0, -1] = 1
    z = np.diag([w ** j for j in range(d)])
    return x, z, w

def comm(a,b):
    return a@b - b@a

if __name__ == "__main__":

    for d in [2]:
        x, z, w = qudit_ops(d)
        i = np.identity(d)
        xix = np.kron(np.kron(i,i),z)
        print(np.isclose(np.trace(x),0), np.isclose(np.trace(z), 0), np.isclose(0,np.trace(xix)))
  
    y = x@z

    # x = np.array([[0,1],[1,0]])
    # z = np.array([[1,0],[0,-1]])
    # y = np.array([[0, -1j],[1j, 0]])

    # TODO: Ensure validity of implemented unsigned expression