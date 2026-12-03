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


from lcg_plus.base import State
from lcg_plus.operations.gaussian_unitaries import squeezing, rotation, beam_splitter, expand_displacement_vector
from lcg_plus.operations.channels import loss_channel_matrices
import numpy as np
from lcg_plus.helper.conversions import dB_to_r
from lcg_plus.states.nongauss import prepare_sqz_cat_coherent

def get_alpha(num : int, r_cat : float, grid : str):
    """Get the amplitude of the squeezed cat state for the desired grid and number of breeding rounds
    """
    if grid == 'rect':
        alpha = np.sqrt(num)*np.sqrt(np.pi/2)*np.exp(r_cat) #Rectangular
    elif grid == 'square':
        alpha = np.sqrt(num)*np.sqrt(np.pi)/2*np.exp(r_cat) #Square
    elif grid == 'hex':
        alpha = np.sqrt(num)*np.sqrt(np.pi)*np.exp(r_cat) #Rectangular
    return alpha

def squeezed_cat_constants(num : int, r : float, grid : str, eta : float):
    hbar = 2
    alpha = get_alpha(num, r, grid)
    mu_p = np.sqrt(2*hbar * eta) * alpha * np.exp(r)
    sigma_p = eta * hbar/2 *np.exp(2*r) + 1 - eta
    delta = 2 * (1-eta) * alpha **2/sigma_p
    omega = mu_p/sigma_p
    return omega, delta

def squeezed_cat_seed_state(num : int, r_dB : float, parity : int, grid : str, eta : float, fast = False):
    """Get the lossy squeezed cat seed state

    Args:
        num : number of seed states 
        r_dB : cat squeezing in dB
        parity: parity of the cat
        grid : grid to align the cat amplitude with, rect, square or hex
        eta : transmissivity of the loss channel applied to the cat
        fast : use fast rep or not

    Returns:
        seed_state : lcg_plus.base.State
        
    """
    r_cat = dB_to_r(r_dB)

    alpha = get_alpha(num, r_cat, grid)
        
    seed_state = prepare_sqz_cat_coherent(r_cat, alpha, parity, fast)

    if grid =='hex':
        seed_state.apply_gaussian_unitary(squeezing(np.log(3**(1/4)), 2*np.pi/4))
     
    #Apply loss to squeezed cat
    if eta != 1:
        X, Y = loss_channel_matrices(np.array([eta]),np.zeros(1))
        seed_state.apply_gaussian_channel(X,Y)

    seed_state.normalise()
    return seed_state

def sample_seed_state(seed_state, num_samples : int) -> np.ndarray:
    """Draw p-quadrature samples from the seed state

    Args:
        seed_state : lcg_plus.base.State
        num_samples : number of desired samples
    
    Returns:
        p-quadrature samples
    """
    seed_state.apply_gaussian_unitary(rotation(np.pi/2)) #Rotate so the p-quadrature is sampled
    samples, rejects = seed_state.sample_dyne(modes = [0], shots = num_samples)
    return samples


def sample_p_quadrature_seed_state(num : int, r_dB : float, parity : int, grid : str, eta : float, shots : int):
    """Rejection sampling routine for getting the p-samples for the lossy squeezed cat state
    """
    #Calculate some constants first
    hbar = 2
    r = dB_to_r(r_dB)
    alpha = get_alpha(num, r, grid)
    norm = (1+ (-1)**parity * np.exp(-2*alpha**2))
    mu_p = np.sqrt(2*hbar * eta) * alpha * np.exp(r)
    sigma_p = eta * hbar/2 *np.exp(2*r) + 1 - eta
    delta = 2 * (1-eta) * alpha **2/sigma_p
    omega = mu_p/sigma_p

    #Generate candidate samples from the normal distribution
    candidate_samples = np.random.normal(0, np.sqrt(sigma_p), shots)

    #Compute the Gaussian envelope and the cosine function for these samples
    envelope = gaussian(candidate_samples, 0, sigma_p) / norm
    cosine = np.cos(omega * candidate_samples)

    upper_bound = envelope * (1 + np.exp(-delta) )
    probability = envelope * (1 + (-1)**parity * np.exp(-delta) * cosine)

    #Rejection
    y = np.random.uniform(size=shots) * upper_bound

    samples = candidate_samples[probability >= y]
    rejects = candidate_samples[probability < y]

    return samples, rejects


def gaussian(p, mu, sigma):
    """A single-variate Gaussian function
    """
    return np.exp(-0.5*(p-mu)**2 / sigma) / np.sqrt(2*np.pi*sigma)

def squeezed_cat_p_marginal(p : np.ndarray, num : int, r_dB : float, parity : int, grid : str, eta : float):
    """The marginal probability of the lossy squeezed cat in the p-quadrature.
    """
    #Calculate some constants first
    hbar = 2
    r = dB_to_r(r_dB)
    alpha = get_alpha(num, r, grid)
    norm = (1+ (-1)**parity * np.exp(-2*alpha**2))
    mu_p = np.sqrt(2*hbar * eta) * alpha * np.exp(r)
    sigma_p = eta * hbar/2 *np.exp(2*r) + 1 - eta
    delta = 2 * (1-eta) * alpha **2/sigma_p
    omega = mu_p/sigma_p

    envelope = gaussian(p,0,sigma_p)
    oscillation = 1 + (-1)**parity * np.exp(-delta) * np.cos(omega * p)

    norm = (1+ (-1)**parity * np.exp(-2*alpha**2))
    return envelope * oscillation / norm

def squeezed_cat_upper_bound(p : np.ndarray, num : int, r_dB : float, parity : int, grid : str, eta : float):
    """The upper bound on the marginal probability of the lossy squeezed cat in the p-quadrature.
    """
    #Calculate some constants first
    hbar = 2
    r = dB_to_r(r_dB)
    alpha = get_alpha(num, r, grid)
    norm = (1+ (-1)**parity * np.exp(-2*alpha**2))
    mu_p = np.sqrt(2*hbar * eta) * alpha * np.exp(r)
    sigma_p = eta * hbar/2 *np.exp(2*r) + 1 - eta
    delta = 2 * (1-eta) * alpha **2/sigma_p

    return gaussian(p,0,sigma_p)*(1 + np.exp(-delta))/norm

# Two-mode general photon subtraction circuit
def GPS_circuit(r : float, theta : float, phi : float, n :int, alpha = 0.0+0.0j, inf = 1e-8):
    """Simulate the generation of a squeezed cat state via generalised photon subtraction on a two-mode Gaussian state.
    Args: 
        r (float): squeezing
        theta (float): beamsplitter transmissivity angle
        phi (float): rotation on mode 0 before the beamsplitter
        alpha (complex): displacement in mode 0
    Return

        state : lcg_plus.base.State
    """
    state = State(2)
    state.apply_gaussian_unitary(symp_mat = squeezing(r,0),modes = [0]) #Squeeze first mode in x
    state.apply_gaussian_unitary(symp_mat = squeezing(r,np.pi),modes = [1]) #Squeezed second mode in p
    state.apply_gaussian_unitary(symp_mat = rotation(phi),modes = [0]) #Rotate first mode by angle phi
    state.apply_gaussian_unitary(symp_mat = beam_splitter(theta,0)) #Apply the phase-less beamsplitter
    
    disp = np.sqrt(2*state.hbar) * np.array([alpha.real,alpha.imag])
    state.apply_displacement(expand_displacement_vector(d=disp, target_modes=[0],total_modes=2)) #Apply a displacement on the first mode
    
    state.post_select_fock(mode = 0, photon_number=n, infidelity = inf) #Project the first mode on photon number n
    state.apply_gaussian_unitary(symp_mat = rotation(-phi/2 - np.pi/4)) #Rotate output mode by -(\phi+\pi/2)/2
    return state

