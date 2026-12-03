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
from scipy.optimize import minimize
from catprep import get_alpha

hbar = 2

def C_coeffs(theta, eps):
    c = np.array([1.0+0j])
    for th in theta:
        new = np.zeros(len(c)+2, complex)
        new[1:-1] += 2*c
        new[2:]   += eps*np.exp(1j*th)*c
        new[:-2]  += eps*np.exp(-1j*th)*c
        c = new
    return c                      # index m' = -N..N  ->  c[N+m']

def R(theta, eps):
    N = len(theta); c = C_coeffs(theta, eps)
    return abs(c[N+1] / c[N])

def optimal_phases(N, eps, trials=50, rng=np.random.default_rng(0)):
    best = None
    for _ in range(trials):
        res = minimize(lambda x: -R(np.append(x, 0.0), eps),
                       rng.uniform(-np.pi, np.pi, N-1), method='Nelder-Mead',
                       options={'xatol':1e-10, 'fatol':1e-14})
        if best is None or res.fun < best.fun: best = res
    th = np.append(best.x, 0.0)
    
    return th - th.mean(), -best.fun

def herald_point(theta, omega_eta, Bmat):
    p_in = theta / omega_eta  # input-cat momenta 
    return (Bmat @ p_in)[:-1]                # measured outcomes p_1..p_{N-1}

def optimal_cat_momenta(num, omega):
    return np.array([np.pi * (num+1-2*k)/(num+2) for k in range(1,num+1)])/omega

def optimal_p_values(mu, num):
    ns = range(1,num)
    return np.pi/2 * hbar/mu * np.array([np.sqrt(n*(n+1)) for n in ns]) / (num+2)

def optimal_cat_p_values_loss(num, omega, delta):
    theta, _ = optimal_phases(num, np.exp(-delta))
    p = theta/omega
    #period = 2*np.pi/omega
    #k = np.round(p/period) 
    #p -= k * period 
    return p
