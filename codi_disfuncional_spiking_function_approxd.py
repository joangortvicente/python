import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


#Define the basic parameters of the network
N_I = 1300
N_X = 1530
K =420
n_timesteps = 3000
n_timestepsxd=300
h = 0.03
threshold = 10
V_reset = -10
spike_max = 30 #maximum voltge
m_X = 1
tau = 0.2
J_IX = 3
J_II = -1
V_0 = np.random.normal(-0, 0.1, N_I) #Initial conditions
std_b_ext=3.8
b_ext=np.random.normal(0,std_b_ext,N_I)
#define sparse connectivity matrices and external Poisson spiketrains
ST_X = np.random.binomial(1, m_X*h, (N_X, n_timesteps))
J_ext = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_ext[0:2,:]=np.random.binomial(1,1.2*K/N_X,(2, N_X))*J_IX/np.sqrt(K)
J_rec = np.random.binomial(1, K/N_I, (N_I, N_I))*J_II/np.sqrt(K)+np.eye(N_I)*(V_reset-threshold)*tau




m_inputs=[]
#applies Newton method with the connectivities
for I in tqdm(np.linspace(-3,3,80),desc='inputs'):
    V_array = np.zeros((N_I, n_timesteps))
    V_array_passive = np.zeros((N_I, n_timesteps))
    ST_I = np.zeros((N_I, n_timesteps))
    V_array[:, 0] = V_0
    for i in np.arange(1, n_timestepsxd):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*I)*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
        ST_I[:, i] = (threshold < V_array[:, i]).astype(int)
    t_window=0.6
    m_array=np.sum(ST_I,axis=1)/(h*n_timesteps)
    m_inputs.append(m_array)
m_inputs=np.array(m_inputs)
def f(x):
    return -x**2
input=f(np.linspace(-3,3,80))

a=np.random.normal(0,1/N_I,N_I)

beta=0.033
for n in tqdm(range(300),desc='gradient descent'):
    deltaa=np.zeros(N_I)
    for i in range(80):
        deltaa+=(1/80)*(input[i]-np.dot(m_inputs[i,:],a))*m_inputs[i]
    a+=beta*deltaa
    
input=np.linspace(-3,3,n_timesteps)
for i in np.arange(1, n_timesteps):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i-1])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
    ST_I[:, i] = (threshold < V_array[:, i]).astype(int) 

t_window=0.3
m_array=np.array([np.sum(ST_I[:,i:i+int(t_window/h)],axis=1)/t_window for i in range(n_timesteps-int(t_window/h))]).T
readout=np.dot(a,m_array)
print(readout.shape)
plt.plot(input[:len(readout)],readout)
plt.show()

print(deltaa)