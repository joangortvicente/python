import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


# Define the basic parameters of the network
N_I = 1000
N_X = 1530
K = 130
n_timesteps = 3000
h = 0.03893
threshold = 10
V_reset = -3
spike_max = 30  # maximum voltge
m_X = 1.6
tau = 0.2
J_IX = 3
J_II = -1
V_0 = np.random.normal(-0, 0.0, N_I)  # Initial conditions
std_b_ext = 8.8
b_ext = np.random.normal(0, std_b_ext, N_I)
b_ext[0:10] = 2.1* \
    np.array([-2.7, -2.1, -1.5, -0.9, -0.3, 0.9, 1.5, 2.1, 2.7, 3.3])
#b_ext[0:10] = [-3, -2.4, -1.8, -1.2, -0.6, 0.6, 1.2,1.8, 2.4, 3]
# define sparse connectivity matrices and external Poisson spiketrains
ST_X = np.random.binomial(1, m_X*h, (N_X, n_timesteps))
J_ext = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_ext[0:2, :] = np.random.binomial(1, 1.2*K/N_X, (2, N_X))*J_IX/np.sqrt(K)
J_rec = np.random.binomial(1, K/N_I, (N_I, N_I)) * \
    J_II/np.sqrt(K)+np.eye(N_I)*(V_reset-threshold)*tau

# sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I, n_timesteps))
V_array_passive = np.zeros((N_I, n_timesteps))
ST_I = np.zeros((N_I, n_timesteps))
V_array[:, 0] = V_0
ETA = np.random.normal(0, 0, (N_I, n_timesteps))
effective_input = np.linspace(-3, 3, n_timesteps)
input = np.linspace(-3, 3, n_timesteps)+tau*6 / \
    (h*n_timesteps)*np.ones(n_timesteps)


# applies Newton method with the connectivities
for i in tqdm(np.arange(1, n_timesteps), desc='integration voltages'):
    V_array[:, i] = V_array[:, i-1] + (1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(
        J_rec, ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1])+np.sqrt(h)*ETA[:, i])
    ST_I[:, i] = (threshold < V_array[:, i]).astype(int)


# rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I, n_timesteps))-V_array)*ST_I

plt.plot(np.linspace(0, 20, int(0.03*n_timesteps)),
         V_array[300, int(0.2*n_timesteps):int(0.23*n_timesteps)])
plt.show()

t_window = 0.6
m_array = np.array([np.sum(ST_I[:, i:i+int(t_window/h)], axis=1) /
                   t_window for i in range(n_timesteps-int(t_window/h))]).T
plt.plot(np.linspace(0, 40, n_timesteps-int(t_window/h)), m_array[10, :])
plt.show()


a_array = S_array = np.random.normal(0, 1, N_I)
beta = 0.13
time_array = np.linspace(0, 40, n_timesteps-int(t_window/h))


def beta_scaling(n):
    return beta*(1-(99/100)*n/(83+n))


for n in tqdm(range(930), desc='integration weights'):

    S_array = (1/(h*n_timesteps))*np.sum(np.array([(-(effective_input[i])**2
                                                    - np.dot(a_array/N_I, m_array[:, i]))*ST_I[:, i] for i in range(n_timesteps-int(t_window/h))]), axis=0)
    a_array += beta_scaling(n)*S_array



uncontroled_readout = [np.dot(a_array/N_I, m_array[:, i])
                       for i in range(n_timesteps-int(t_window/h))]
plt.plot(time_array, uncontroled_readout, color='blue')

plt.plot(time_array, -effective_input[-len(time_array):]**2)
plt.show()
print(np.isnan(a_array))

for i in range(15):
    spikes_I = h*np.where(ST_I[i, int(0.2*n_timesteps):int(0.23*n_timesteps)] == 1)[0]

    plt.scatter(spikes_I, (i) * np.ones(len(spikes_I)), c='blue')

plt.show()

# aquí comencen els plots
yellow_shades = [
    '#b58900',
    '#c89c00',
    '#d9ae00',
    '#eac100',
    '#fbd300',
    '#ffdc00',
    '#ffe200',
    '#ffee00',
    '#fff500',
    '#ffff00']

for i in range(10):
    spike_times = np.where(np.array(ST_I)[i, :] == 1)[0]
    plt.scatter(spike_times, i*np.ones(len(spike_times)),
                color=yellow_shades[i])
plt.xlabel('time')
plt.ylabel('neuron index')
plt.title('rate coding ')
plt.show()

for i in range(10):
    plt.plot(np.linspace(-3, 3, n_timesteps),
             V_array[i, :], color=yellow_shades[i])
plt.plot(np.linspace(-3, 3, n_timesteps),
         V_array[5, :], color=yellow_shades[5], label='neuron indices')

plt.xlabel('time')
plt.ylabel('membrane potential')
plt.legend()
plt.title('rate coding')
plt.show()

plt.plot(effective_input[-len(uncontroled_readout):],
         uncontroled_readout, c='#4682B4', label='output')
plt.title('rate coding')
plt.plot(effective_input, -effective_input**2, c='blue', label='goal')

plt.xlabel('external input')
plt.ylabel('latent variable')
plt.legend()
plt.title('rate coding + 25% silencing')
plt.show()

#optogenetic silencing

surviving=np.random.binomial(1,0.75,N_I)
V_array = np.zeros((N_I, n_timesteps))
V_array_passive = np.zeros((N_I, n_timesteps))
ST_I = np.zeros((N_I, n_timesteps))
V_array[:, 0] = V_0
# applies Newton method with the connectivities
for i in tqdm(np.arange(1, n_timesteps), desc='integration voltages'):
    V_array[:, i]=surviving*V_array[:, i]
    V_array[:, i] = V_array[:, i-1] + (1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(
        J_rec, ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1])+np.sqrt(h)*ETA[:, i])
    ST_I[:, i] = (threshold < V_array[:, i]).astype(int)


# rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I, n_timesteps))-V_array)*ST_I


t_window = 0.6
m_array = np.array([np.sum(ST_I[:, i:i+int(t_window/h)], axis=1) /
                   t_window for i in range(n_timesteps-int(t_window/h))]).T

uncontroled_readout = [np.dot(a_array/N_I, m_array[:, i])
                       for i in range(n_timesteps-int(t_window/h))]

plt.plot(effective_input[-len(uncontroled_readout):],
         uncontroled_readout, c='#4682B4', label='output')
plt.title('rate coding')
plt.plot(effective_input, -effective_input**2, c='blue', label='goal')

plt.xlabel('external input')
plt.ylabel('latent variable')
plt.legend()
plt.title('rate coding + 25% silencing')
plt.show()