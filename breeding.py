# Copyright © 2025 Technical University of Denmark

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from copy import deepcopy
from lcg_plus.operations.gaussian_unitaries import beam_splitter, expand_symplectic_matrix
from lcg_plus.properties.normalisation import calculate_norm
from thewalrus.symplectic import xpxp_to_xxpp


def compute_output_grid_state(seed_state, num : int, results : list, phases = None):
    """Simulate the breeding of num copies of the seed_state by iterating
    over the two-mode circuit in Fig. 1c.

    Args:
        seed_state : lcg_plus.base.State
        num : number of seed states
        results : list of homodyne measurement results
        phases : list of homodyne measurement angles, p-quadrature by default
        
    Returns:
        grid_state : lcg_plus.base.State
        prob : measurement probability
    """
    grid_state = deepcopy(seed_state)

    if phases == None:
        phases = [np.pi/2]*(num-1)
    
    for i in range(1,num): #Iterate the two-mode beamsplitting + homodyning circuit num-1 times

        grid_state.add_state(seed_state) #Tensor product the grid state with a seed state

        #Apply the beam splitter
        S = beam_splitter(np.arccos(np.sqrt(1/(1+i))),0)
        #S = beam_splitter(np.arccos(np.sqrt(1/(1+i))),np.pi/3) #S for hexagonal cats
        grid_state.apply_gaussian_unitary(symp_mat = S)
        
        #Measure the p-quadrature in the first mode
        grid_state.post_select_homodyne(modes = [0], phases = [phases[i-1]], results = [results[i-1]])
        
        #Simplify the grid state my merging peaks with equal means
        grid_state.reduce_equal_means()

    norm, log_norm = calculate_norm(grid_state)
            
    return grid_state, norm


def cascade_symp_mat(num : int):
    """Generate the symplectic matrix of the beamsplitter cascade one beamsplitter at a time.
    """
    Stot = np.eye(2*num)
    for i in range(1,num):
        S = S = expand_symplectic_matrix(beam_splitter(np.arccos(np.sqrt(1/(1+i))),0), target_modes = [i-1,i], total_modes=num)
        Stot = S @ Stot
    return xpxp_to_xxpp(Stot)

def cascade_B_mat(num):
    """Generate the orthogonal B matrix of the beamsplitter cascade from the formula in the Appendix.
    """
    B = np.zeros((num,num))
    for k in range(num-1):
        for j in range(num):
            if j <= k: 
                B[k,j] = 1/np.sqrt((k+1)*(k+2))
            elif j == k+1:
                B[k,j] = -np.sqrt((k+1)/(k+2))

    B[num-1,:] = 1/np.sqrt(num)
    return B
        
