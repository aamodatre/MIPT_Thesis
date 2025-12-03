import numpy as np

# unconnected protocol - connect the next one to the right

# case A
a = np.array([
        [2,0],
        [0,2],
        ], dtype = np.int8)

# case B
b = np.array([
        [0,2],
        [2,0],
        ], dtype = np.int8)

# case C
c1 = np.array([
        [0,0,1,1],
        [0,2,0,0],
        [1,0,0,1],
        [1,0,1,0],
        ], dtype = np.int8)

c2 = np.array([
        [0,0,2],
        [0,2,0],
        [2,0,0],
        ], dtype = np.int8)

# case D
d1 = np.array([
        [2,0,0,0],
        [0,0,1,1],
        [0,1,0,1],
        [0,1,1,0],
        ], dtype = np.int8)

d2 = np.array([
        [2,0,0],
        [0,0,2],
        [0,2,0],
        ], dtype = np.int8)

# case E
#   +1
ep = np.array([
        [0,1,0,1],
        [1,0,1,0],
        [0,1,0,1],
        [1,0,1,0],
        ], dtype = np.int8)

#    0
eo = np.array([
        [0,1,1],
        [1,0,1],
        [1,1,0],
        ], dtype = np.int8)

#   -1
en = np.array([
        [0,1,1,0],
        [1,0,0,1],
        [1,0,0,1],
        [0,1,1,0],
        ], dtype = np.int8)

# case F
#   pppp
pppp1 = np.array([
        [0,0,0,0,1,1],
        [0,0,1,1,0,0],
        [0,1,0,1,0,0],
        [0,1,1,0,0,0],
        [1,0,0,0,0,1],
        [1,0,0,0,1,0],
        ], dtype = np.int8)

pppp2 = np.array([
        [0,0,0,0,2],
        [0,0,1,1,0],
        [0,1,0,1,0],
        [0,1,1,0,0],
        [2,0,0,0,0],
        ], dtype = np.int8)

pppp3 = np.array([
        [0,0,0,1,1],
        [0,0,2,0,0],
        [0,2,0,0,0],
        [1,0,0,0,1],
        [1,0,0,1,0],
        ], dtype = np.int8)

pppp4 = np.array([
        [0,0,0,2],
        [0,0,2,0],
        [0,2,0,0],
        [2,0,0,0],
        ], dtype = np.int8)


#   popp
popp = np.array([
        [0,0,0,1,1],
        [0,0,1,1,0],
        [0,1,0,0,1],
        [1,1,0,0,0],
        [1,0,1,0,0],
        ], dtype = np.int8)

#   pnpp
pnpp = np.array([
        [0,0,0,1,0,1],
        [0,0,1,0,1,0],
        [0,1,0,1,0,0],
        [1,0,1,0,0,0],
        [0,1,0,0,0,1],
        [1,0,0,0,1,0],
        ], dtype = np.int8)

#   onpp
onpp = np.array([
        [0,0,1,0,1],
        [0,0,1,1,0],
        [1,1,0,0,0],
        [0,1,0,0,1],
        [1,0,0,1,0],
        ], dtype = np.int8)

#   pnpo
pnpo = np.array([
        [0,0,0,1,1],
        [0,0,1,0,1],
        [0,1,0,1,0],
        [1,0,1,0,0],
        [1,1,0,0,0],
        ], dtype = np.int8)

#   onpo
onpo = np.array([
        [0,0,1,1],
        [0,0,1,1],
        [1,1,0,0],
        [1,1,0,0],
        ], dtype = np.int8)

#   pnpn
pnpn1 = np.array([
        [0,0,0,1,1,0],
        [0,0,1,0,0,1],
        [0,1,0,1,0,0],
        [1,0,1,0,0,0],
        [1,0,0,0,0,1],
        [0,1,0,0,1,0],
        ], dtype = np.int8)

pnpn2 = np.array([
        [0,0,0,2,0],
        [0,0,1,0,1],
        [0,1,0,0,1],
        [2,0,0,0,0],
        [0,1,1,0,0],
        ], dtype = np.int8)

#   onpn
onpn = np.array([
        [0,0,1,1,0],
        [0,0,1,0,1],
        [1,1,0,0,0],
        [1,0,0,0,1],
        [0,1,0,1,0],
        ], dtype = np.int8)

#   nnpp
nnpp1 = np.array([
        [0,0,1,0,0,1],
        [0,0,0,1,1,0],
        [1,0,0,1,0,0],
        [0,1,1,0,0,0],
        [0,1,0,0,0,1],
        [1,0,0,0,1,0],
        ], dtype = np.int8)

nnpp2 = np.array([
        [0,0,1,0,1],
        [0,0,0,2,0],
        [1,0,0,0,1],
        [0,2,0,0,0],
        [1,0,1,0,0],
        ], dtype = np.int8)

#   nnpo
nnpo = np.array([
        [0,0,1,0,1],
        [0,0,0,1,1],
        [1,0,0,1,0],
        [0,1,1,0,0],
        [1,1,0,0,0],
        ], dtype = np.int8)

#   nnpn
nnpn = np.array([
        [0,0,1,0,1,0],
        [0,0,0,1,0,1],
        [1,0,0,1,0,0],
        [0,1,1,0,0,0],
        [1,0,0,0,0,1],
        [0,1,0,0,1,0],
        ], dtype = np.int8)

#   nnon
nnon = np.array([
        [0,0,1,1,0],
        [0,0,0,1,1],
        [1,0,0,0,1],
        [1,1,0,0,0],
        [0,1,1,0,0],
        ], dtype = np.int8)

#   nnnn
nnnn = np.array([
        [0,0,1,1,0,0],
        [0,0,0,0,1,1],
        [1,0,0,1,0,0],
        [1,0,1,0,0,0],
        [0,1,0,0,0,1],
        [0,1,0,0,1,0],
        ], dtype = np.int8)

test_cases = np.array([a, b, c1, c2, d1, d2, ep, eo, en, 
                    pppp1, pppp2, pppp3, pppp4, 
                    popp, pnpp, onpp, pnpo, onpo,
                    pnpn1, pnpn2, onpn, nnpp1, nnpp2, nnpo, 
                    nnpn, nnon, nnnn], dtype = object)