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

from catprep import sample_p_quadrature_seed_state
from breeding import cascade_B_mat

import numpy as np
from time import time


def process_samples(input_samples, num):
    num_samples = len(input_samples)
    k = int(np.floor(num_samples / num))
    output_samples = input_samples[:num * k].reshape([num, k])
    B = cascade_B_mat(num)

    output_samples = (B @ output_samples)[0:num-1,:] #Discard the last one
    
    return output_samples

parity = 0
shots = 10_000_000
grid = 'square'

ns = np.arange(8,14)
etas = np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95])
r_dBs = np.array([-12,-15])

np.random.seed(100)

if __name__ == "__main__":

    for i, num in enumerate(ns):
        B = cascade_B_mat(num)
        for j, eta in enumerate(etas):
            for k, r_dB in enumerate(r_dBs):
                print(f'Sampling num={num} r={r_dB} eta={eta}')
                t0 = time ()
                input_samples, rejects = sample_p_quadrature_seed_state(num, r_dB, parity, grid, eta, shots)
                t1 = time()
                print(f'{len(input_samples)} samples generated in {t1-t0} s')

                output_samples = process_samples(input_samples, num)
                t2 = time()
                print(f'Samples processed in {t2-t1} s')
                
                np.save(f'results/samples_num={num}_r={r_dB}_eta={eta}.npy', output_samples)
                t3 = time()

                print(f'{output_samples.shape} samples saved in {t3-t2} s')
