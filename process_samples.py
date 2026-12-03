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
from breeding import compute_output_grid_state
from catprep import squeezed_cat_seed_state
from lcg_plus.properties.effective_squeezing import effective_squeezing

grid = 'square'
parity = 0
ns = np.arange(8,14)
etas = np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95])
r_dBs = np.array([-12,-15])

shots = 100_000
num_batches = 10 #Process data in batches

def compute_batch(seed_state, num, samples_batch):
    num_samples = samples_batch.shape[1]
    Dx = np.zeros(num_samples, dtype=complex)
    Dp = np.zeros(num_samples, dtype=complex)

    for i in range(num_samples):
        out, prob = compute_output_grid_state(seed_state, num , results = samples_batch[:,i])
        
        Dp[i] = effective_squeezing(out, 'sp')
        Dx[i] = effective_squeezing(out, 'sx')
        
    return Dp, Dx

if __name__ == "__main__":

    for i, num in enumerate(ns):
        for j, eta in enumerate(etas):
            for k, r_dB in enumerate(r_dBs):
                print(f'Processing num={num} r={r_dB} eta={eta}')
                samples = np.load(f'results/samples_num={num}_r={r_dB}_eta={eta}.npy')

                seed_state = squeezed_cat_seed_state(num, r_dB, parity, grid, eta)

                #Length check
                samples_dim, num_samples = samples.shape
                if num - 1 != samples_dim:
                    print('Sample dimension incompatibility.')
                    continue

                num_samples_batch = int(shots/num_batches)
                samples_batched = samples[:,:shots].reshape([samples_dim, num_batches, num_samples_batch])
                
                for b in range(num_batches):
                    t0 = time()
                    Dp, Dx = compute_batch(seed_state, num, samples_batched[:,b,:])
                    np.save(f'results/Dp_num={num}_r={r_dB}_eta={eta}_batch={b}.npy', Dp)
                    np.save(f'results/Dx_num={num}_r={r_dB}_eta={eta}_batch={b}.npy', Dx)
                    t1 = time()
                    print(f'Finished processing batch {b} in {t1-t0} s.')