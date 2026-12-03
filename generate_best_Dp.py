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
from time import time
from lcg_plus.helper.conversions import dB_to_r
from catprep import squeezed_cat_seed_state, squeezed_cat_constants
from breeding import cascade_B_mat, compute_output_grid_state
from optimal_points import optimal_phases, herald_point
from lcg_plus.properties.effective_squeezing import effective_squeezing


def find_optimal_points(num : int, r_dB : float, grid : str, eta: float):
    r = dB_to_r(r_dB)
    omega, delta = squeezed_cat_constants(num, r, grid, eta)
    Bmat = cascade_B_mat(num)
    theta, best = optimal_phases(num, np.exp(-delta))
    return herald_point(theta, omega, Bmat)

def compute_effective_squeezing(num : int, r_dB : float, parity : int, grid : str, eta: float, p_points : np.ndarray):
    seed_state = squeezed_cat_seed_state(num, r_dB, parity, grid, eta)
    out, prob = compute_output_grid_state(seed_state, num , results = p_points)
    Dp = effective_squeezing(out, 'sp')
    Dx = effective_squeezing(out, 'sx')
    Ds = np.sqrt((Dp ** 2 + Dx ** 2)/2)
    return Dp, Dx, Ds
        

parity = 0
grid = 'square'
ns = np.arange(2,14)
r_dBs = np.array([-12,-15])
etas = np.linspace(1,0.9,51) 

if __name__ == "__main__":

    for i, num in enumerate(ns):
        for k, r_dB in enumerate(r_dBs):
            Dp = np.zeros(len(etas))
            Dx = np.zeros(len(etas))
            Ds = np.zeros(len(etas))
            for j, eta in enumerate(etas):
            
                print(f'Computing best output state for num={num} r={r_dB} eta={eta}')
                t0 = time ()
                samples = find_optimal_points(num, r_dB, grid, eta)
                t1 = time()
                #print(f'Optimal samples found in {t1-t0} s')

                np.save(f'best/samples_num={num}_r={r_dB}_eta={eta}.npy', samples)
                Dp[j], Dx[j], Ds[j] = compute_effective_squeezing(num, r_dB, parity, grid, eta, samples)
                t2 = time()
                #print(f'Output state evaluated in {t2-t1} s')

                if eta in [1.0,0.99,0.98,0.97,0.96,0.95]:
                    Dp_sample = np.load(f'samples/Dp_num={num}_r={r_dB}_eta={eta}.npy')
                    Dx_sample = np.load(f'samples/Dx_num={num}_r={r_dB}_eta={eta}.npy')

                    Dp_sample_best = np.min(Dp_sample)
                    Dx_sample_best = np.min(Dx_sample)
                    Ds_sample_best = np.sqrt((Dp_sample_best **2 + Dx_sample_best**2)/2)
                    print('Optimal Dp <= sampled Dp', Dp[j] <= Dp_sample_best)
                    print('Optimal Dx <= sampled Dx', Dx[j] <= Dx_sample_best)
                    print('Optimal Ds <= sampled Ds', Ds[j] <= Ds_sample_best)

                    print('Difference', np.abs(Ds_sample_best - Ds[j]))
                
            np.save(f'best/Dp_num={num}_r={r_dB}.npy', Dp)
            np.save(f'best/Dx_num={num}_r={r_dB}.npy', Dx)
            np.save(f'best/Ds_num={num}_r={r_dB}.npy', Ds)
            print(f'Data saved for num={num} r={r_dB}')

               
        