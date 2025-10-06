import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


#Define the basic parameters of the network
N_I = 1800
N_X = 1530
K =1600
n_timesteps = 9000
h = 0.03
threshold = 10
V_reset = -10
spike_max = 30 #maximum voltge
m_X = 1
tau = 0.2
J_IX = 9
J_II = -3
V_0 = np.random.normal(-0, 0.1, N_I) #Initial conditions
std_b_ext=
b_ext=np.random.normal(0,std_b_ext,N_I)
#define sparse connectivity matrices and external Poisson spiketrains
ST_X = np.random.binomial(1, m_X*h, (N_X, n_timesteps))
J_ext = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_ext[0:2,:]=np.random.binomial(1,1.2*K/N_X,(2, N_X))*J_IX/np.sqrt(K)
J_rec = np.random.binomial(1, K/N_I, (N_I, N_I))*J_II/np.sqrt(K)+np.eye(N_I)*(V_reset-threshold)*tau

#sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I, n_timesteps))
V_array_passive = np.zeros((N_I, n_timesteps))
ST_I = np.zeros((N_I, n_timesteps))
V_array[:, 0] = V_0

effective_input=3*np.sin(0.1*h*np.arange(n_timesteps))
input=np.sin(0.1*h*np.arange(n_timesteps))+tau*np.cos(0.1*h*np.arange(n_timesteps))


#applies Newton method with the connectivities
for i in tqdm(np.arange(1, n_timesteps),desc='integration voltages'):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
    ST_I[:, i] = (threshold < V_array[:, i]).astype(int)


#rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I, n_timesteps))-V_array)*ST_I

plt.plot(np.linspace(0,20,n_timesteps),V_array[300,:])
plt.show()

t_window=0.6
m_array=np.array([np.sum(ST_I[:,i:i+int(t_window/h)],axis=1)/t_window for i in range(n_timesteps-int(t_window/h))]).T
plt.plot(np.linspace(0,40,n_timesteps-int(t_window/h)),m_array[10,:])
plt.show()


a_array=np.zeros((N_I,n_timesteps-int(t_window/h)))
S_array=np.zeros((N_I,n_timesteps-int(t_window/h)))
a_array[:,0]=S_array[:,0]=np.random.normal(0,0.3/N_I,N_I)
beta=3
time_array=np.linspace(0,40,n_timesteps-int(t_window/h))
for n in [1]:   
    for i in tqdm(range(1,n_timesteps-int(t_window/h)),desc='integration weights'):
        if i<=6000:
            S_array[:,i]=S_array[:,i-1]+h*((beta/(1+beta))*1*(-(effective_input[i-1])**2
            -np.dot(a_array[:,i-1],m_array[:,i-1]))*ST_I[:,i-1]-0.06*h*S_array[:,i-1])
            a_array[:,i]=a_array[:,i-1]+0.0003*h*(1*S_array[:,i-1]-0*a_array[:,i-1])
        else:
            a_array[:,i]=a_array[:,i-1]
    controled_readout=[(1/(1+beta))*np.dot(a_array[:,i],m_array[:,i])-(beta/(1+beta))*effective_input[i]**2 for i in range(n_timesteps-int(t_window/h))]
    uncontroled_readout=[np.dot(a_array[:,i],m_array[:,i]) for i in range(n_timesteps-int(t_window/h))]  
    plt.plot(time_array,uncontroled_readout,color='blue')

    plt.plot(time_array,-effective_input[-len(time_array):]**2)
plt.show()
    
controled_readout=[(1/(1+beta))*np.dot(a_array[:,i],m_array[:,i])-(beta/(1+beta))*effective_input[i]**2 for i in range(n_timesteps-int(t_window/h))]
uncontroled_readout=[np.dot(a_array[:,i],m_array[:,i]) for i in range(n_timesteps-int(t_window/h))]  

time_array=np.linspace(0,40,n_timesteps-int(t_window/h))
plt.plot(time_array,controled_readout)
plt.plot(time_array,-effective_input[-len(time_array):]**2)
plt.show()
plt.plot(time_array,uncontroled_readout)

plt.plot(time_array,-effective_input[-len(time_array):]**2)
plt.show()

a_diff=np.diff(a_array,axis=1)
a_diff_norm=np.linalg.norm(a_diff,axis=0)
print(a_diff.shape)
plt.plot(np.arange(len(a_diff_norm)),a_diff_norm)
plt.show()
plt.plot(time_array, np.absolute(-effective_input[-len(time_array):]**2-uncontroled_readout))
plt.show()



