import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the basic parameters of the network
N_I = 1000
N_E = 1000
N_X = 1000
K = 333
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
std_b_ext = 3
b_ext = np.random.normal(0, std_b_ext, N_I+N_E)
# define sparse connectivity matrices and external Poisson spiketrains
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
input = np.sin(h*np.arange(n_timesteps))
# applies Newton method with the connectivities
for i in tqdm(np.arange(1, n_timesteps), 'numeric integration'):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
    ST[:, i] = (threshold < V_array[:, i]).astype(int)

# for i in np.arange(1, n_timesteps):
#    V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext*input[i])*h+np.dot(J_rec-np.eye(N_I)*(V_reset-threshold)*tau,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))

# rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I+N_E, n_timesteps))-V_array)*ST


# plots voltages
plt.plot(np.linspace(0, 2, int(2/h)), V_array[3, :int(2/h)], c='#f3cc26')
plt.plot(np.linspace(0, 2, int(2/h)), V_array[1998, :int(2/h)], c='#dab20c')
plt.plot(np.linspace(0, 2, int(2/h)), threshold *
         np.ones(int(2/h)), linestyle='--', color='gray')
plt.xlabel('time')
plt.ylabel('voltage')
plt.show()


# plots some spike trains
for i in range(15):
    spikes_I = h*np.where(ST[i, -int(0.9*n_timesteps)
                          :-int(0.7*n_timesteps)] == 1)[0]
    spikes_X = h*np.where(ST[N_E+i, -int(0.9*n_timesteps)
                          :-int(0.7*n_timesteps)] == 1)[0]
    plt.scatter(spikes_I, (15 + i) * np.ones(len(spikes_I)), c='blue')
    plt.scatter(spikes_X, i * np.ones(len(spikes_X)), c='red')

plt.xlabel('time')
plt.ylabel('neurons')
plt.yticks([])
plt.show()

# computes population averages with a given time window
time_window = 0.6
m_E_array = [np.sum(ST[:N_E, i:i+int(time_window/h)])/(time_window*N_E)
             for i in range(n_timesteps-int(time_window/h))]
m_I_array = [np.sum(ST[-N_I:, i:i+int(time_window/h)])/(time_window*N_I)
             for i in range(n_timesteps-int(time_window/h))]
m_E_array=m_E_array[-3000:]
m_I_array=m_I_array[-3000:]
# plots population average versus time
plt.plot(np.arange(0, len(m_E_array) * h, h),
         m_I_array, c='blue', label='Inhibition')

plt.plot(np.arange(0, len(m_I_array) * h, h),
         m_E_array, c='red', label='External Excitation')

plt.xlabel('time')
plt.ylabel('population firing rate')
plt.legend()
plt.show()


print(len(m_E_array))
print(np.sqrt(K)*(J_EE*m_E_array[300]+J_EI*m_I_array[300]+J_EX))
print(J_EE+J_EI+J_EX)
