import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

N=16000
n_timesteps = 3000
h = 0.003


tau=1.5
xd=np.sqrt(tau)*3.3
J_EX = 1.5*xd
J_EE = 3*xd
J_EI = -9*xd
v_E=-5.753594339107504
q_E=0.0341665058332446
q_I=0.11691999678328503
threshold =18
V_reset = -3
x_vector=np.random.normal(0,1,N)

eta=np.random.normal(0,np.sqrt(h),(N,n_timesteps))

V_0 = np.random.normal(0, 10, N)
V_array = np.zeros((N, n_timesteps))
#V_array_passive = np.zeros((N_I, n_timesteps))
ST = np.zeros((N, n_timesteps))
V_array[:, 0] = V_0
t_bound=0.1*h*n_timesteps
time_array=np.linspace(0,t_bound,n_timesteps)

for i in tqdm(np.arange(1, n_timesteps)):
    V_array[:,i]=V_array[:,i-1]+(1/tau)*(h*(-V_array[:,i-1]+v_E*np.ones(N)+np.sqrt(J_EE**2*q_E+J_EI**2*q_I+J_EX**2)*x_vector)+np.sqrt(J_EE**2*0.1+J_EI**2*0.2)*eta[:,i-1])+(V_reset-threshold)*ST[:,i-1]
    ST[:, i] = (threshold < V_array[:, i]).astype(int)
V_array=V_array+(30-threshold)*ST
time_window=1  
m_E_array=[1*np.sum(ST[:,i:i+int(time_window/h)])/(time_window*(N)) for i in range(n_timesteps-int(time_window/h))]
m_E_values=np.array([np.sum(ST[i,-2900:])/(h*2900) for i in range(N)])

plt.plot(time_array[-int(0.9*n_timesteps):],V_array[0,-int(0.9*n_timesteps):],color='yellow')
plt.show()

plt.plot(time_array[-int(0.9*len(m_E_array)):],m_E_array[-int(0.9*len(m_E_array)):])
plt.show()

q_E=np.mean(m_E_values**2)
print(f'q_E={q_E}')

