import numpy as np
# import networkx as nx
from scipy.sparse.csgraph import connected_components
import itertools as it
import matplotlib.pyplot as plt
import unitary_cases as uc
# from unitary_cases import test_cases

def init_AM(Nq:np.ndarray):
    """
    Initialize Adjacency matrix

    Parameters:
    Nq : Num of qudits in the 1D chain
    """
    return 2 * np.identity(Nq, dtype = np.int8)

def entropy(AM, ai, af):
    Nq = AM.shape[0]
    assert af >= ai, "Incorrect Indexing"

    if ai == af:
        entropy = (AM[ai, :ai].sum() + AM[ai,ai+1:].sum())/2
    
    elif af >= Nq:
        x = np.roll(AM,(Nq-1) - af, axis = (0, 1))
        entropy = x[ai+(Nq-1-af):,: ai + (Nq-1-af)].sum()/2

    else:
        entropy = (AM[ai:af+1, :ai].sum() + AM[ai:af+1, af+1:].sum())/2
    
    assert entropy == int(entropy), "Erroneous Entropy"
    return int(entropy)

def stab_len_dist(AM):
    # count length of each stabilizer
    AM_diag_indices = np.diag_indices(AM.shape[0])                          # elim. diagonal double counting
    AM[AM_diag_indices] //=2

    edge_list = np.column_stack(np.where(AM))
    edge_vals = np.array([AM[edge[0], edge[1]] for edge in edge_list])
    edge_list = np.repeat(edge_list, edge_vals, axis = 0)                   # repeat node-loops twice
    edge_list = edge_list[edge_list[:, 0] <= edge_list[:, 1]]               # eliminate replicas
    stab_lens = edge_list[:, 1] - edge_list[:, 0]
    uniq_lens, len_freq = np.unique(stab_lens, return_counts=True)

    D = np.zeros(AM.shape[0], dtype = np.float32)                           # stab len dist
    D[uniq_lens] = len_freq
    D /= AM.shape[0]                                                        # normalization
    return D

def entropy_profile(AM):
    """
    characterize a stabilizer state
    by its bipartite entropies
    """
    Nq = AM.shape[0]
    max_offset = Nq//2

    entropy_profile = ''
    for offset in range(max_offset):
        ent_range = Nq if offset < Nq//2-1 or Nq%2 == 1 else Nq//2
        for i in range(ent_range):
            entropy_profile += str(entropy(AM, i, i+offset))

        if offset < Nq//2-1:
            entropy_profile += '-'

    return entropy_profile
    
def IN_loop_check(AM,j):
    """
    Intra-qudit Loop Check : Determine entropy 
    across the isolated bipartition (j, j+1)
    """
    
    Nq = AM.shape[0]
    k = (j+1) % Nq

    if j == Nq - 1:
        IN = np.roll(AM, -j, axis = (0,1))[0:2, 0:2]

    else:
        IN = AM[j:k+1, j:k+1]

    return (IN.sum() - IN.trace())/2

def EX_loop_check(AM, j, nSL):
    """
    Extra-qudit Loop Check - determine the directions & lengths 
    of the stabilizer strings extending from the qudits (j, j+1)

    nSL : num. of self loops
    """

    # Step 1 : roll j to 0 
    # Advantages :
    #   reduces the number of cases
    #   only lengths need to be determined

    Nq = AM.shape[0]
    AM_rolled = np.roll(AM, -j, axis = (0,1))
    # print("\nRolled Matrix \n", AM_rolled)

    # nEX count
    nEX = AM_rolled[0:2, 2:].sum() / 2

    # select stabilizers
    x = np.where(AM_rolled[0][2:])[0] + 1
    y = np.where(AM_rolled[1][2:])[0] + 1

    # double loop indices <--> nSL = 1
    if x.shape[0] == 1 and AM_rolled[0][2:][x-1] == 2:
        x = np.array(2*list(x)).flatten()

    if y.shape[0] == 1 and AM_rolled[1][2:][y-1] == 2:
        y = np.array(2*list(y)).flatten()

    ex_case = 0     # flag
    
    if not x.shape[0]:
        ex_case = 1
        # x = np.zeros(2, dtype = np.int8)
        AM_rolled[0:2, 0:2] = np.array([[0,1],
                                        [1,0],], dtype = np.int8)
        stabilzer_swap = np.array([1,0], dtype = np.int8) if not y[0] == y[1] else np.array([1,1], dtype = np.int8)
        AM_rolled[y[0]+1, 0:2] = stabilzer_swap
        AM_rolled[0:2, y[0]+1] = stabilzer_swap

    elif not y.shape[0]:
        ex_case = 2
        # y = np.zeros(2, dtype = np.int8)
        AM_rolled[0:2, 0:2] = np.array([[0,1],
                                        [1,0],], dtype = np.int8)
        stabilzer_swap = np.array([0,1], dtype = np.int8) if not x[0] == x[1] else np.array([1,1], dtype = np.int8)
        AM_rolled[x[1]+1, 0:2] = stabilzer_swap
        AM_rolled[0:2, x[1]+1] = stabilzer_swap

    if nEX == 1 and not ex_case:
        res = np.sign(x-y)
        # print(f"{res = }")
        assert res.shape[0] == 1
        match res[0]:
            case (1):
                # print(f"Case {res[0]}")

                # modify rows
                AM_rolled[0:2, x[0]+1] = np.array([0,1], dtype = np.int8)
                AM_rolled[0:2, y[0]+1] = np.array([1,0], dtype = np.int8)
                
                # modify columns
                AM_rolled[:, 0:2] = AM_rolled[0:2].T
                # AM_rolled[x[0]+1,0:2] = np.array([0,1], dtype = np.int8)
                # AM_rolled[y[0]+1,0:2] = np.array([1,0], dtype = np.int8)

            case (0):
                # print(f"Case {res[0]}")
                pass # no change

            case (-1):
                # print(f"Case {res[0]}")
                pass # no change

    elif nEX == 2 and not ex_case:
        assert x.shape[0] == 2
        assert y.shape[0] == 2
        res = np.sign(np.subtract.outer(x, y).flatten())
        # print(f"{res = }")
        match tuple(res):

            ###################################
            case (1,1,1,1):     # pppp / pppp
                # print(f"doing case {res}, swap")
                AM_rolled[[0,1]] = AM_rolled[[1,0]]
                AM_rolled[:, [0,1]] = AM_rolled[:, [1,0]]

            case (1,0,1,1):     # popp
                # print(f"doing case {res}, swap = easq")
                AM_rolled = easq(AM_rolled, x, y)                

            case (1,-1,1,1):    # pnpp / pnpp
                # print(f"doing case {res}, easq")
                AM_rolled = easq(AM_rolled, x, y)

            ###################################
            case (0,-1,1,1):    # onpp
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)
            
            case (1,-1,1,0):    # pnpo
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)

            case (0,-1,1,0):    # onpo
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)

            ###################################
            case (1,-1,1,-1):   # pnpn / pnpn
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)
                
            case (0,-1,1,-1):   # onpn
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)

            case (-1,-1,1,1):   # nnpp / nnpp
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)
            
            case (-1,-1,1,0):   # nnpo
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)
            
            case (-1,-1,1,-1):  # nnpn / nnpn
                 # print(f"doing case {res}, easq") 
                AM_rolled = easq(AM_rolled, x, y)
            
            case (-1,-1,0,-1):  # nnon
                # print(f"doing case {res}, easq = ID")
                AM_rolled = easq(AM_rolled, x, y)
            
            case (-1,-1,-1,-1):  # nnnn / nnnn
                # print(f"doing case {res}, id")
                pass    # no change

    return nEX, np.roll(AM_rolled, j, axis = (0,1))

def easq(AM_rolled, x, y):
    """
    easq : Extend `a` Shorten `q`
    
    Sub-function of Unitary(AM, j)
    Recurring function addressing cases of nEx = 2
    """

    # modify rows
    AM_rolled[0, y[0]+1] += 1 # AM_rolled[1, y[0]+1]
    AM_rolled[1, x[-1]+1] += 1 # AM_rolled[0, x[-1]+1]
    
    AM_rolled[1, y[0]+1] -= 1
    AM_rolled[0, x[-1]+1] -= 1 

    # # modify columns
    AM_rolled[:, 0:2] = AM_rolled[0:2].T
    # AM_rolled[y[0]+1, 0] += 1 # AM_rolled[y[0]+1, 1]
    # AM_rolled[x[-1]+1, 1] += 1 # AM_rolled[x[-1]+1, 0]
    
    # AM_rolled[y[0]+1, 1] -= 1
    # AM_rolled[x[-1]+1, 0] -= 1
    return AM_rolled

def unitary(AM, j):
    """
    Apply a Clifford unitary on site j,(j+1)%Nq

    AM : adjacency matrix of the stabilizer state
    """
    Nq = AM.shape[0]                                # number of qudits
    k = (j+1) % Nq                                  
    AM_Uj = 0                                       # Final adjacency matrix

    # self-loop check
    nSL = (AM[j,j] + AM[k,k])/2                     # count self-loops
    SL = np.roll(AM, -j, axis = (0,1))              # rolled AM for SL-check

    # in-loop check - inter qudit loops
    if nSL == 2:
        SL[0:2, 0:2] = np.rot90(SL[0:2, 0:2], -1)
        nIN = 0
        nEX = 0
        AM_Uj = np.roll(SL, j, axis = (0,1))
    
    elif nSL == 1:
        nIN = 0
    
    elif nSL == 0:
        nIN = IN_loop_check(AM, j)

        if nIN == 2:    # no change
            nEX = 0
            AM_Uj = AM

    # ex-loop check
    if type(AM_Uj) == int:
        nEX, AM_Uj = EX_loop_check(AM, j, nSL)

    # validate_AM(AM_Uj)
    return (nSL, nIN, nEX), AM_Uj

def state_char_by_unitary(AM):
    # print(AM)
    for x in range(AM.shape[0]):
        (nSL, nIN, nEX), AM_Uj = unitary(AM, x)
        print(f"{nSL = }, {nIN = }, {nEX = }")

def validate_AM(AM):
    """ 
    Check-function to ensure correct AM
    """
    for rc in range(AM.shape[0]):
        assert AM[rc].sum() == 2, "Error: Rowsum != 2"
        assert AM[:, rc].sum() == 2, "Error: Colsum != 2"
    
    assert np.all(AM == AM.T), "Error: AM is not symmetric"

def measure(AM, j):
    """
    Perform a mmt in the limit q-> inf 
    (i.e. basis independent) on site j

    AM : adjacency matrix of the stabilizer state
    """
    # print(AM)
    # roll
    AM_rolled = np.roll(AM, -j, axis = (0,1))

    # replace mmt @ diagonal
    if AM_rolled[0,0] == 2:
        # print("Measured")
        return AM
    
    else:
        AM_rolled[0,0] = 2

    # longer stabilizer 
    #   i. reduce by first subgraph if it exists
    #   ii. else reduce by 1
    # eliminate first subgraph

    num_components, labels = connected_components(AM_rolled, directed = False)          # determine subgraphs
    first_graph_nodes = np.where(labels == 0)[0]
    long_reduce = first_graph_nodes[1] if first_graph_nodes.shape[0] > 1 else 1         # determine node to which the long stabilizer is reduced to
    # print(first_graph_nodes, long_reduce)
    
    # print(f"{num_components = }")
    # print(f"{labels = }")
    # print(f"{long_reduce = }")

    # reduce longer stabilizer
    long_loc = np.where(AM_rolled[0])[0][-1]
    AM_rolled[0, long_loc] -= 1                     # row alteration
    AM_rolled[long_reduce, long_loc] += 1
    AM_rolled[long_loc, 0] -= 1                     # column alternation
    AM_rolled[long_loc, long_reduce] += 1       

    # print("Reduced")
    # print(AM_rolled)

    # remove shorter stabilizer
    short_loc = np.where(AM_rolled[0])[0][1]
    AM_rolled[0, short_loc] -= 1
    AM_rolled[:,0] = AM_rolled[0]                             # copy changes to columns

    # print("Subtracted")
    # print(AM_rolled)

    # pregauge
    AM_pregauge = pregauge(AM_rolled.copy())
    # print("Pregauge")
    # print(AM_pregauge)
    # print(np.where(AM_pregauge.sum(axis = 0) < 2)[0])

    # Empty bond connection
    assert np.all(AM_pregauge == AM_pregauge.T), "pre-gauge failed validation"
    if not np.all(AM_pregauge.sum(axis = 0) == 2*np.ones(AM_pregauge.shape[0])):
        # print("Failed pre-gauge")
        # print(AM_rolled)

        missing_bond_loc = np.where(AM_pregauge.sum(axis = 0) < 2)[0]
        assert missing_bond_loc.shape[0] == 1
        # print(f"{missing_bond_loc = }")

        AM_rolled[long_reduce, long_loc] -= 1
        AM_rolled[missing_bond_loc, long_loc] += 1
        
        AM_rolled[long_loc, long_reduce] -= 1
        AM_rolled[long_loc, missing_bond_loc] += 1

        # print(AM_rolled)

        # rerun pregauge and gauge
        AM_pregauge = pregauge(AM_rolled)
        # print("Pregauge")
        # print(AM_pregauge)

    # gauge
    AM_gauge = gauge(AM_pregauge)
    # print("Gauge")
    # print(AM_gauge)

    # roll back
    AM_meas = np.roll(AM_gauge, j, axis = (0,1))
    return AM_meas

def pregauge(AM):

    # convert AM to Edge list
    edge_list = np.column_stack(np.where(AM))
    edge_vals = np.array([AM[edge[0], edge[1]] for edge in edge_list])
    edge_list = np.repeat(edge_list, edge_vals, axis = 0)                   # repeat node-loops twice
    edge_list = edge_list.astype(np.float32)                                # float-conv for reconnecting edges
    edge_list = edge_list[edge_list[:, 0] <= edge_list[:, 1]]               # eliminate replicas

    # eliminate mmt node
    assert np.all(edge_list[0] == edge_list[1]), "Edge list incorrect - Mmt node not repeated"
    edge_list = edge_list[2:]                                               # eliminate mmt node
    # print(edge_list, edge_vals)
    
    # add 0.5 to each node
    for n_edge, edge in enumerate(edge_list):
        # identify all edges after the current edge from the same node

        # print(f"{edge = }")
        node_edges = np.where(edge_list[:, 0].astype(np.int32) == edge[0].astype(np.int32))[0]
        addToEdges = np.setdiff1d(node_edges, range(n_edge+1))                                      # identify edges to be clipped
        # print(addToEdges)
        edge_list[addToEdges, 0] += 0.5                         # add 0.5 for each clipping instance
                                                                # two clipping instances move the edge
        edge_list[:] = edge_list[np.lexsort((edge_list[:,1].astype(np.int32), edge_list[:,0].astype(np.int32)))]

    # round down 
    edge_list = edge_list.astype(np.int32)
    # print(edge_list)

    AM_pregauge = np.diag(np.zeros(AM.shape[0], dtype = np.int32))      # new array
    AM_pregauge[0,0] = 2                                                # mmt node

    edges, edge_counts = np.unique(edge_list, return_counts = True, axis = 0)       # identify edges and their frequency
    # print(edges, edge_counts)

    for n_edge, edge in enumerate(edges):       # fill up AM_pregauge
        # rules:

        # self-loops must have a count of two in AM_pregauge
        #       if edge_count == 1 then add it twice
        #       if edge_count == 2 then add each edge once

        # node-node edges must have a count of 1 in AM_pregauge tri-upper
        #       assert edge_count == 1

        if len(set(edge)) == 1 and edge_counts[n_edge] == 1:
            AM_pregauge[edge[0], edge[1]] += 2*edge_counts[n_edge]

        elif len(set(edge)) == 1 and edge_counts[n_edge] == 2:
            AM_pregauge[edge[0], edge[1]] += 1*edge_counts[n_edge]

        elif len(set(edge)) == 2:
            AM_pregauge[edge[0], edge[1]] += 1 * edge_counts[n_edge]
            AM_pregauge[edge[1], edge[0]] += 1 * edge_counts[n_edge]

        else:
            raise ValueError; "Incorrect Adjacency Matrix"
        
    return AM_pregauge

def gauge(AM):
    # convert AM to Edge list
    edge_list = np.column_stack(np.where(AM))
    edge_vals = np.array([AM[edge[0], edge[1]] for edge in edge_list])
    edge_list = np.repeat(edge_list, edge_vals, axis = 0)                   # repeat node-loops twice
    edge_list = edge_list.astype(np.float32)                                # float-conv for reconnecting edges
    edge_list = edge_list[edge_list[:, 0] >= edge_list[:, 1]]               # eliminate replicas 

    # eliminate mmt node
    assert np.all(edge_list[0] == edge_list[1]), "Edge list incorrect - Mmt node not repeated"
    edge_list = edge_list[2:]                                               # eliminate mmt node

    # invert list for gauge convenience
    edge_list = edge_list[::-1]
    # print(edge_list, edge_vals)
    
    # subtract 0.5 from each node
    for n_edge, edge in enumerate(edge_list):

        # identify all edges after the current edge from the same node
        # print(f"{edge = }")
        node_edges = np.where(np.ceil(edge_list[:, 0]) == np.ceil(edge[0]))
        subFromEdges = np.setdiff1d(node_edges, range(n_edge+1))                                      # identify edges to be clipped
        # print(subFromEdges)
        edge_list[subFromEdges, 0] -= 0.5                           # sub 0.5 for each clipping instance
                                                                    # two clipping instances move the edge
        edge_list[:] = edge_list[np.lexsort((-np.ceil(edge_list[:,1]), -np.ceil(edge_list[:,0])))]

    # round up 
    edge_list = np.ceil(edge_list).astype(np.int32)
    # print(edge_list)

    AM_gauge = np.diag(np.zeros(AM.shape[0], dtype = np.int32))     # new array
    AM_gauge[0,0] = 2                                               # mmt node

    edges, edge_counts = np.unique(edge_list, return_counts = True, axis = 0)       # identify edges and their frequency
    # print(edges, edge_counts)

    for n_edge, edge in enumerate(edges):       # fill up AM_gauge
        # rules:

        # self-loops must have a count of two in AM_pregauge
        #       if edge_count == 1 then add it twice
        #       if edge_count == 2 then add each edge once

        # node-node edges must have a count of 1 in AM_pregauge tri-upper
        #       assert edge_count == 1

        if len(set(edge)) == 1 and edge_counts[n_edge] == 1:
            AM_gauge[edge[0], edge[1]] += 2*edge_counts[n_edge]

        elif len(set(edge)) == 1 and edge_counts[n_edge] == 2:
            AM_gauge[edge[0], edge[1]] += 1*edge_counts[n_edge]

        elif len(set(edge)) == 2:
            AM_gauge[edge[0], edge[1]] += 1 * edge_counts[n_edge]
            AM_gauge[edge[1], edge[0]] += 1 * edge_counts[n_edge]

        else:
            raise ValueError; "Incorrect Adjacency Matrix"

    return AM_gauge

def simple_measure(AM, j):
    """
    Perform a mmt in the limit q-> inf 
    (i.e. basis independent) on site j

    Mmt is performed using the simple rule:
    - connect the longer unconnected stabilizer to the empty bond
    
    AM : adjacency matrix of the stabilizer state
    """
    # print("Simple Measure")

    AM_rolled = np.roll(AM, -j, axis = (0,1))
    # print(AM_rolled)

    # replace mmt @ diagonal
    if AM_rolled[0,0] == 2:
        # print("Measured")
        return AM

    else:
        AM_rolled[0,0] = 2

    # remove shorter stabilizer
    short_loc = np.where(AM_rolled[0])[0][1]
    AM_rolled[0, short_loc] -= 1
    AM_rolled[:,0] = AM_rolled[0]                             # copy changes to columns

    # print("Subtracted")
    # print(AM_rolled)

    # reduce longer stabilizer

    long_loc = np.where(AM_rolled[0])[0][-1]
    # print(f"{long_loc = }")

    # print("Reduced")
    # print(AM_rolled)

    # move instead of reduce here
    if not np.all(AM_rolled.sum(axis = 0) == 2*np.ones(AM_rolled.shape[0])):

        missing_bond_loc = np.where(AM_rolled.sum(axis = 0) < 2)[0]
        assert missing_bond_loc.shape[0] == 1
        # print(f"{missing_bond_loc = }")

        AM_rolled[0, long_loc] -= 1
        AM_rolled[missing_bond_loc, long_loc] += 1
        
        AM_rolled[long_loc, 0] -= 1
        AM_rolled[long_loc, missing_bond_loc] += 1

        # print(AM_rolled)

    AM_meas = np.roll(AM_rolled, j, axis = (0,1))

    return AM_meas

def maximal_measure(AM, j):
    
    Nq = AM.shape[0]                # num. qudits
    Nm = Nq - 1                     # num. qudits for maximal ent.
    
    off_diag_contents = np.full(Nm//2 + Nm%2, 2)
    AM_max = np.diag(off_diag_contents, Nm//2)

    if Nm % 2 == 1:
        AM_max[0, -1] += 1
        AM_max[0 , Nm//2] -= 1
        AM_max[Nm//2, -1] -= 1

    AM_max += AM_max.T

    # add column
    AM_max = np.insert(AM_max, j, 0, axis = 0)
    AM_max = np.insert(AM_max, j, 0, axis = 1)
    AM_max [j, j] = 2

    # validate_AM(AM_max)
    return AM_max

def sub_maximal_measure(AM, j):
    
    Nq = AM.shape[0]                # num. qudits
    Nm = Nq - 1                     # num. qudits for maximal ent.
    AM_max = np.zeros((Nm, Nm), dtype = np.int8)

    if Nq > 1:

        if Nm == 1:
            AM_max[0 , Nm - 1] += 2
        
        elif Nm == 2:
            AM_max[0 , Nm - 1] += 2
            AM_max += AM_max.T

        elif Nm > 2:
            
            AM_max[0, 1] += 1
            AM_max[Nm - 2, Nm - 1] += 1

            off_diag_contents = np.full(Nm - 2, 1)
            AM_max += np.diag(off_diag_contents, 2)
            AM_max += AM_max.T

    # add column
    AM_max = np.insert(AM_max, j, 0, axis = 0)
    AM_max = np.insert(AM_max, j, 0, axis = 1)
    AM_max [j, j] = 2
    
    # validate_AM(AM_max)
    return AM_max


def connected_sub_maximal_measure(AM, j):
    
    Nq = AM.shape[0]

    # connected components
    num_components, inds_components = connected_components(AM, directed = False)
    inds_connected = np.where(inds_components == inds_components[j])[0]
    inds_to_replace = np.setdiff1d(inds_connected, j)
    Nm = inds_to_replace.shape[0]

    # Nq = AM.shape[0]                # num. qudits
    # Nm = Nq - 1                     # num. qudits for maximal ent.
    AM_max = np.zeros((Nm, Nm), dtype = np.int8)

    if Nq > 1:

        if Nm == 1:
            AM_max[0 , Nm - 1] += 2
        
        elif Nm == 2:
            AM_max[0 , Nm - 1] += 2
            AM_max += AM_max.T

        elif Nm > 2:
            
            AM_max[0, 1] += 1
            AM_max[Nm - 2, Nm - 1] += 1

            off_diag_contents = np.full(Nm - 2, 1)
            AM_max += np.diag(off_diag_contents, 2)
            AM_max += AM_max.T


    # replace connected components in A for all but j
    AM_meas = AM.copy()
    AM_meas[inds_to_replace, inds_to_replace[:, np.newaxis]] = AM_max

    # add column
    AM_meas[j] = 0 # np.insert(AM_max, j, 0, axis = 0)
    AM_meas[:, j] = 0 # np.insert(AM_max, j, 0, axis = 1)
    AM_meas [j, j] = 2

    # validate_AM(AM_meas)
    return AM_meas

def connected_maximal_measure(AM, j):

    Nq = AM.shape[0]

    # connected components
    num_components, inds_components = connected_components(AM, directed = False)
    inds_connected = np.where(inds_components == inds_components[j])[0]
    inds_to_replace = np.setdiff1d(inds_connected, j)
    Nm = inds_to_replace.shape[0]

    off_diag_contents = np.full(Nm//2 + Nm%2, 2)
    AM_max = np.diag(off_diag_contents, Nm//2)

    if Nm % 2 == 1:
        AM_max[0, -1] += 1
        AM_max[0 , Nm//2] -= 1
        AM_max[Nm//2, -1] -= 1

    AM_max += AM_max.T

    # replace connected components in A for all but j
    AM_meas = AM.copy()
    AM_meas[inds_to_replace, inds_to_replace[:, np.newaxis]] = AM_max

    # add column
    AM_meas[j] = 0 # np.insert(AM_max, j, 0, axis = 0)
    AM_meas[:, j] = 0 # np.insert(AM_max, j, 0, axis = 1)
    AM_meas [j, j] = 2

    # validate_AM(AM_meas)
    return AM_meas



if __name__ == "__main__":
    ...
    # for tc in uc.test_cases:
    #     print("-"*20, "\n")
    #     print(tc)
    #     print("-"*20, "\n")

    #     for qudit in range(tc.shape[0]):
    #         print(f"measure {qudit}", "\n")
    #         tc_meas = connected_sub_maximal_measure(tc, qudit)
    #         print(tc_meas)
    ...

    # Testing Unitary Cases
    # count = 0
    # cutoff = 1
    # for tc in uc.test_cases:
    #     if count == cutoff:
    #         break

    #     print(count+1)
    #     print(tc)
    #     (nSL, nIN, nEX), new_tc = unitary(tc, 0)
    #     print("\n"*1)
    #     print(f"{nSL = }, {nIN = }, {nEX = }")
    #     print(new_tc)
        
    #     plt.show()
    #     print("-"*20,"\n"*4)
    #     count += 1

    # Testing Measurement results between 
    # two measurement functions
    # cutoff = 26
    # for ntc, tc in enumerate(uc.test_cases):
    #     if ntc == cutoff:
    #         break
    #     print(f"{ntc = }")
    #     tc_mmt = measure(tc, 0)
    #     print(f"{tc_mmt = }")
    #     tc_mmt_simple = simple_measure(tc, 0)
    #     print(f"{tc_mmt_simple = }")
    #     print(np.all(tc_mmt == tc_mmt_simple))

    # # Test Samples
    # 1 f = simple_measure(uc.a, 0)
    # 2 f = simple_measure(uc.b, 0)
    # 3 f = simple_measure(uc.c1, 0)
    # 4 f = simple_measure(uc.c2, 0)
    # 5 f = simple_measure(uc.d1, 0)
    # 6 f = simple_measure(uc.d2, 0)
    # 7 f = simple_measure(uc.ep, 0)
    # 8 f = simple_measure(uc.eo, 0)
    # 9 f = simple_measure(uc.en, 0)
    # 10 f = simple_measure(uc.pppp1, 0)  # solved
    # 11 f = simple_measure(uc.pppp2, 0)  # solved
    # 12 f = simple_measure(uc.pppp3, 0)  # solved
    # 13 f = simple_measure(uc.pppp4, 0)  # solved
    
    # 14 f = simple_measure(uc.popp, 0)   # solved
    # 15 f = simple_measure(uc.pnpp, 0)   # solved
    # 16 f = simple_measure(uc.onpp, 0)
    # 17 f = simple_measure(uc.pnpo, 0)   # solved
    # 18 f = simple_measure(uc.onpo, 0)
    # 19 f = simple_measure(uc.pnpn1, 0)  # solved
    # 20 f = simple_measure(uc.pnpn2, 0)  # solved
    # 21 f = simple_measure(uc.onpn, 0)                       # simple is not maxxed
    # 22 f = simple_measure(uc.nnpp1, 0)
    # 23 f = simple_measure(uc.nnpp2, 0)
    # 24 f = simple_measure(uc.nnpo, 0)
    # 25 f = simple_measure(uc.nnpn, 0)                       # simple is not maxxed
    # 26 f = simple_measure(uc.nnon, 0)                       # simple is not maxxed
    # 27 f = simple_measure(uc.nnnn, 0)
    # validate_AM(f)

    # a = np.array([
    #             [0,1,1,0],
    #             [1,0,0,1],
    #             [1,0,0,1],
    #             [0,1,1,0],
    #             ],dtype = np.int8)

    # b = np.array([
    #             [0,0,1,1],
    #             [0,0,1,1],
    #             [1,1,0,0],
    #             [1,1,0,0],
    #              ],dtype = np.int8)

    # c = np.array([
    #             [0,0,2,0],
    #             [0,0,0,2],
    #             [2,0,0,0],
    #             [0,2,0,0],
    #              ],dtype = np.int8)

    # d = np.array([
    #             [0,0,1,1,0],
    #             [0,0,0,1,1],
    #             [1,0,0,0,1],
    #             [1,1,0,0,0],
    #             [0,1,1,0,0],
    #              ],dtype = np.int8)

    # e = np.array([
    #             [0,1,1,0,0],
    #             [1,0,0,1,0],
    #             [1,0,0,0,1],
    #             [0,1,0,0,1],
    #             [0,0,1,1,0],
    #              ],dtype = np.int8)

    # f = np.array([
    #             [0,2,0,0,0,0],
    #             [2,0,0,0,0,0],
    #             [0,0,0,2,0,0],
    #             [0,0,2,0,0,0],
    #             [0,0,0,0,0,2],
    #             [0,0,0,0,2,0],
    #              ],dtype = np.int8)

    # g = np.array([
    #             [0,0,2,0,0,0],
    #             [0,0,0,0,2,0],
    #             [2,0,0,0,0,0],
    #             [0,0,0,0,0,2],
    #             [0,2,0,0,0,0],
    #             [0,0,0,2,0,0],
    #              ],dtype = np.int8)

    # h = np.array([
    #             [0,1,1,0,0,0],
    #             [1,0,0,1,0,0],
    #             [1,0,0,0,1,0],
    #             [0,1,0,0,0,1],
    #             [0,0,1,0,0,1],
    #             [0,0,0,1,1,0],
    #              ],dtype = np.int8)

    # i = np.array([
    #             [0,1,0,1,0,0],
    #             [1,0,0,1,0,0],
    #             [0,0,0,0,1,1],
    #             [1,1,0,0,0,0],
    #             [0,0,1,0,0,1],
    #             [0,0,1,0,1,0],
    #              ],dtype = np.int8)
    
    # j1 = np.array([
    #             [2,0,0,0],
    #             [0,0,1,1],
    #             [0,1,0,1],
    #             [0,1,1,0],
    #             ],dtype = np.int8)
    
    # j2 = np.array([
    #             [0,0,1,1],
    #             [0,2,0,0],
    #             [1,0,0,1],
    #             [1,0,1,0],
    #             ],dtype = np.int8)

    # j3 = np.array([
    #             [0,0,0,1,1,0],
    #             [0,2,0,0,0,0],
    #             [0,0,0,0,0,2],
    #             [1,0,0,0,1,0],
    #             [1,0,0,1,0,0],
    #             [0,0,2,0,0,0],
    #             ],dtype = np.int8)
    
    # j4 = np.array([
    #             [0,0,0,0,1,1],
    #             [0,2,0,0,0,0],
    #             [0,0,0,0,1,1],
    #             [0,0,0,2,0,0],
    #             [1,0,1,0,0,0],
    #             [1,0,1,0,0,0],
    #             ],dtype = np.int8)
    
    # k = np.array([
    #             [0,1,0,1],
    #             [1,0,1,0],
    #             [0,1,0,1],
    #             [1,0,1,0],
    #             ],dtype = np.int8)
    
    # l = np.array([
    #             [0,1,1,0],
    #             [1,0,0,1],
    #             [1,0,0,1],
    #             [0,1,1,0],
    #             ],dtype = np.int8)


    # m = np.array([
    #         [0,0,0,0,1,1],
    #         [0,0,1,1,0,0],
    #         [0,1,0,1,0,0],
    #         [0,1,1,0,0,0],
    #         [1,0,0,0,0,1],
    #         [1,0,0,0,1,0],
    #         ],dtype = np.int8)

    # pnpp1 = np.array([
    #         [0,0,0,1,0,1],
    #         [0,0,1,0,1,0],
    #         [0,1,0,0,1,0],
    #         [1,0,0,0,0,1],
    #         [0,1,1,0,0,0],
    #         [1,0,0,1,0,0],
    #         ],dtype = np.int8)

    # pnpp2 = np.array([
    #         [0,0,0,1,0,1],
    #         [0,0,1,0,1,0],
    #         [0,1,0,1,0,0],
    #         [1,0,1,0,0,0],
    #         [0,1,0,0,0,1],
    #         [1,0,0,0,1,0],
    #         ],dtype = np.int8)

    # pnpp3 = np.array([
    #         [0,0,0,1,0,1],
    #         [0,0,1,0,1,0],
    #         [0,1,0,0,0,1],
    #         [1,0,0,0,1,0],
    #         [0,1,0,1,0,0],
    #         [1,0,1,0,0,0],
    #         ],dtype = np.int8)

    # # pnpp4 = np.array([
    # #         [0,0,0,0,1,1],
    # #         [0,0,1,1,0,0],
    # #         [0,1,0,1,0,0],
    # #         [0,1,1,0,0,0],
    # #         [1,0,0,0,0,1],
    # #         [1,0,0,0,1,0],
    # #         ],dtype = np.int8)

    test_stab = np.array([
        [0,0,0,0,0,1,0,0,0,1,0,],
        [0,0,1,1,0,0,0,0,0,0,0,],
        [0,1,0,1,0,0,0,0,0,0,0,],
        [0,1,1,0,0,0,0,0,0,0,0,],
        [0,0,0,0,0,1,0,0,0,0,1,],
        [1,0,0,0,1,0,0,0,0,0,0,],
        [0,0,0,0,0,0,0,2,0,0,0,],
        [0,0,0,0,0,0,2,0,0,0,0,],
        [0,0,0,0,0,0,0,0,0,1,1,],
        [1,0,0,0,0,0,0,0,1,0,0,],
        [0,0,0,0,1,0,0,0,1,0,0,],
    ])