import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the basic parameters of the network
N_I = 5000
N_E = 5000
N_X = 2000
K = 1733
n_timesteps = 4000
h = 0.005
threshold = 10
V_reset = -10
spike_max = 30  # maximum voltge
tau = 0.2
J_IX = 8
J_EX = 5
J_EE = 1
J_EI = -3
J_IE = 2
J_II = -5

V_0 = np.random.normal(-0, 0.1, N_I+N_E)  # Initial conditions
std_b_ext = 8.3
b_ext = np.random.normal(0, std_b_ext, N_I+N_E)

# define sparse connectivity matrices and external (in this case constant) inputs
m_Xd = np.ones(N_X)
Jarr_EX = np.random.binomial(1, K/N_X, (N_E, N_X))*J_EX/np.sqrt(K)
Jarr_IX = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_X = np.vstack((Jarr_EX, Jarr_IX))

Jarr_EE = np.random.binomial(1, K/N_E, (N_E, N_E))*J_EE/np.sqrt(K)
Jarr_II = np.random.binomial(1, K/N_I, (N_I, N_I))*J_II/np.sqrt(K)
Jarr_EI = np.random.binomial(1, K/N_I, (N_E, N_I))*J_EI/np.sqrt(K)
Jarr_IE = np.random.binomial(1, K/N_E, (N_I, N_E))*J_IE/np.sqrt(K)
Jarr_E = np.hstack((Jarr_EE, Jarr_EI))
Jarr_I = np.hstack((Jarr_IE, Jarr_II))
J = np.vstack((Jarr_E, Jarr_I))+np.eye(N_I+N_E)*(V_reset-threshold)*tau
m_X = np.dot(J_X, m_Xd)
#m_X = np.sqrt(K)*np.hstack((J_EX*np.ones(N_E), J_IX*np.ones(N_I)))

# sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I+N_E, n_timesteps))
#V_array_passive = np.zeros((N_I, n_timesteps))
ST = np.zeros((N_I+N_E, n_timesteps))
V_array[:, 0] = V_0
effective_input = np.linspace(-3, 3, n_timesteps)
input = np.linspace(-3, 3, n_timesteps)+tau*(6/(h*n_timesteps))*np.ones(n_timesteps)

# applies Newton method with the connectivities
for i in tqdm(np.arange(1, n_timesteps), 'numeric integration'):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
    ST[:, i] = (threshold < V_array[:, i]).astype(int)

# computes population averages with a given time window
ST_E=ST[:N_E]
ST_I=ST[-N_E:]
t_window = 1
m_E_array = np.array([np.sum(ST_E[:, i:i+int(t_window/h)], axis=1) /
                   t_window for i in range(n_timesteps-int(t_window/h))]).T #crea el vector de firing rates E individuals 
m_I_array = np.array([np.sum(ST_I[:, i:i+int(t_window/h)], axis=1) /
                   t_window for i in range(n_timesteps-int(t_window/h))]).T #crea el vector de firing rates individuals 

#plotegem el comportament de la xarxa per comprovar que s'adequa al de la teoria
time_array = np.linspace(-3, 3, n_timesteps-int(t_window/h))
m_E=np.average(m_E_array,axis=0)
m_I=np.average(m_I_array,axis=0)

plt.plot(time_array,m_E,color='red')
plt.plot(time_array,m_I,color='blue')
plt.plot(time_array,1*np.ones(len(time_array)),color='lightcoral')
plt.plot(time_array,2*np.ones(len(time_array)),color='lightskyblue')
plt.show()

for i in range(15):
    spikes_I = h*np.where(ST_I[i, -int(0.9*n_timesteps)
                          :-int(0.7*n_timesteps)] == 1)[0]
    spikes_E = h*np.where(ST_E[i, -int(0.9*n_timesteps)
                          :-int(0.7*n_timesteps)] == 1)[0]
    plt.scatter(spikes_I, (15 + i) * np.ones(len(spikes_I)), c='blue')
    plt.scatter(spikes_E, i * np.ones(len(spikes_E)), c='red')

plt.xlabel('time')
plt.ylabel('neurons')
plt.yticks([])
plt.show()

#defineix els paràmetres per a gradient descent
a_array = S_array = np.random.normal(0, 1, N_E)
beta = 0.13


def beta_scaling(n):
    return beta*(1-(99/100)*n/(83+n))

#implementa gradient descent 
for n in tqdm(range(300930), desc='integration weights'):

    S_array = (1/(h*n_timesteps))*np.sum(np.array([(-(effective_input[i])**2
                                                    - np.dot(a_array/N_E, m_E_array[:, i]))*ST_E[:, i] for i in range(n_timesteps-int(t_window/h))]), axis=0)
    a_array += beta_scaling(n)*S_array


#Definim el readout i fem una gràfica de l'aproximació

readout = [np.dot(a_array/N_E, m_E_array[:, i])
                       for i in range(n_timesteps-int(t_window/h))]
plt.plot(time_array, readout, color='red')

plt.plot(time_array, -np.linspace(-3, 3, n_timesteps-int(t_window/h))**2,color='blue')
plt.show()

