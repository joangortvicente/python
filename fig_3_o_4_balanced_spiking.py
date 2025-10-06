import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


N_I = 2000
N_X = 830
K =438
n_timesteps =1500
h = 0.005
threshold = 10
V_reset = -10
spike_max = 30 #maximum voltge
m_X = 1
tau = 0.2
J_IX = 3
J_II = -3
V_0 = np.random.normal(-0, 0.1, N_I) #Initial conditions
std_b_ext=1.3
b_ext=np.random.normal(0,std_b_ext,N_I)
#define sparse connectivity matrices and external Poisson spiketrains
ST_X = np.random.binomial(1, m_X*h, (N_X, n_timesteps))
J_ext = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_ext[0:2,:]=np.random.binomial(1,1.1*K/N_X,(2, N_X))*J_IX/np.sqrt(K)
J_rec = np.random.binomial(1, K/N_I, (N_I, N_I))*J_II/np.sqrt(K)+np.eye(N_I)*(V_reset-threshold)*tau

#sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I, n_timesteps))
V_array_passive = np.zeros((N_I, n_timesteps))
ST_I = np.zeros((N_I, n_timesteps))
V_array[:, 0] = V_0

m_I_list=[]
for xd in np.linspace(-5,5,30):
    input=6*xd*np.ones(n_timesteps)
    for i in np.arange(1, n_timesteps):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
        ST_I[:, i] = (threshold < V_array[:, i]).astype(int)

    m_I_vec=np.sum(ST_I,axis=1)/(h*n_timesteps)
    m_I_list.append(m_I_vec)

m_I_array=np.array(m_I_list)

indices_first_row=[1,2,13]
indices_second_row=[36,75,68]
indices_array=np.array([indices_first_row,indices_second_row])
#plots some tuning curves to see which to select
for xd in range(83):
   sns.regplot(x=np.linspace(-5,5,30),y=m_I_array[:,xd],color='black',label=f'neurona numero {xd}',lowess=True, scatter=False)
   plt.xlabel('latent variable')
   plt.ylabel('firing rate')
   plt.legend()
   plt.show()

#plots the actual figure
fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(15, 8))

for i in range(2):
    for j in range(3):
        sns.regplot(x=np.linspace(-5,5,30),y=m_I_array[:,indices_array[i,j]],color='black',label=f'neurona numero {xd}',lowess=True, scatter=False,ax=axs[i,j])
        axs[i,j].set_xlabel("latent variable's value")
        axs[i,j].set_ylabel("firing rate")
        if i==0:
            axs[i,j].set_title(f"neuron {1+j} tuning curve")
        else:
            axs[i,j].set_title(f"neuron {1+3+j} tuning curve")
plt.tight_layout()
plt.show()

fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(15, 8))

for i in range(2):
    for j in range(3):
        axs[i,j].plot(np.linspace(-5,5,30),m_I_array[:,indices_array[i,j]],color='black',label=f'neurona numero {xd}')
        axs[i,j].set_xlabel("latent variable's value")
        axs[i,j].set_ylabel("firing rate")
        axs[i,j].set_title(f"neuron {1+i+j} tuning curve")
        
plt.tight_layout()
plt.show()