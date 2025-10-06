import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the basic parameters of the network
N_I = 930
N_E = 930
N_X = 930
K = 300
n_timesteps = 10000
h = 0.01
threshold =0
V_reset = -30
spike_max = 30  # maximum voltge
tau = 0.2

xd=np.sqrt(tau)*1
J_IX = 27*(xd+0.3)
J_EX = 16.5*(xd+0.3)
J_EE = 3*xd
J_EI = -9*xd
J_IE = 6*xd
J_II = -15*xd

V_0 = np.random.normal(-0, 0.1, N_I+N_E)  # Initial conditions
std_b_ext = 8.03
b_ext_1=np.random.normal(0,std_b_ext,N_E+N_I)
b_ext_2=np.random.normal(0,std_b_ext,N_E+N_I)
V_0=V_0+3*b_ext_1+3*b_ext_2

n_neurons_scatter=93
circular_vector_1=8*np.cos(np.linspace(0,2*3.141592,n_neurons_scatter))
circular_vector_2=-8*np.sin(np.linspace(0,2*3.141592,n_neurons_scatter))

b_ext_1[:n_neurons_scatter]=circular_vector_1
b_ext_2[:n_neurons_scatter]=circular_vector_2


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
J_s = (1/xd)*np.vstack((Jarr_E, Jarr_I))
m_X = np.dot(J_X, m_Xd)
m_X[:n_neurons_scatter]=( np.sqrt(K)*J_EX*+1)*np.ones(n_neurons_scatter)
#m_X = np.sqrt(K)*np.hstack((J_EX*np.ones(N_E), J_IX*np.ones(N_I)))

# sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I+N_E, n_timesteps))
#V_array_passive = np.zeros((N_I, n_timesteps))
ST = np.zeros((N_I+N_E, n_timesteps))
s_array=-10*np.ones((N_I+N_E, n_timesteps))
V_array[:, 0] = V_0
t_bound=0.1*h*n_timesteps
time_array=np.linspace(0,t_bound,n_timesteps)
print(time_array)
input_1=3*np.cos(time_array)+np.sin(time_array)
input_2=3*np.cos(time_array)-np.sin(time_array)


#input_1_derivat=(1/h)*np.diff(input_1)
#input_1_derivat=np.append(input_1_derivat,input_1_derivat[-1])

#input_efectiu_1=input_1+tau*input_1_derivat






# applies Newton method with the connectivities
for i in tqdm(np.arange(1, n_timesteps), 'numeric integration'):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X+s_array[:,i-1])*h+np.dot(ST[:, i-1].T,J.T))
    s_array[:, i] = s_array[:, i-1]+0.3*(-s_array[:, i-1]*h+0.3*np.dot(ST[:, i-1].T,J_s.T))
    ST[:, i] = (threshold < V_array[:, i]).astype(int)

ST_E=ST[:N_E]
ST_I=ST[-N_E:]

print(np.mean(s_array[:,-1000:],axis=1))
V_array_passive = np.zeros((N_I+N_E, n_timesteps))
V_array_passive[:,0]=V_0
new_matrix=J-np.eye(N_I+N_E)*(V_reset-threshold)*tau
for i in tqdm(np.arange(1, n_timesteps),'integration V passive'):
    V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X+s_array[:,i-1])*h+np.dot(new_matrix,ST[:, i-1]))

#rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I+N_E, n_timesteps))-V_array)*ST

x_1=(1/((N_E+N_I)*std_b_ext**2))*np.dot(b_ext_1,V_array_passive)
x_2=(1/((N_E+N_I)*std_b_ext**2))*np.dot(b_ext_2,V_array_passive)

#begin plotting the figure
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

#plots voltages
axes[0,0].plot(np.linspace(0,2,3000), V_array[3,-3000:],c='#f3cc26')
axes[0,0].plot(np.linspace(0,2,3000), V_array[98,-3000:],c='#dab20c')
axes[0,0].plot(np.linspace(0,2,3000),threshold*np.ones(int(3000)),linestyle='--',color='gray')
axes[0,0].set_xlabel('time')
axes[0,0].set_ylabel('voltage')




#plots some spike trains
for i in range(n_neurons_scatter):
    
    spikes_E = h*np.where(ST_E[i, -int(0.9*n_timesteps):-int(0.1*n_timesteps)]==1)[0]
    
    axes[0,2].scatter(spikes_E, i * np.ones(len(spikes_E)), c='black',s=10)

axes[0,2].set_xlabel('time')
axes[0,2].set_ylabel('neurons')
axes[0,2].set_yticks([])


#computes population averages with a given time window
time_window=0.4
m_I_array=[10*np.sum(ST_I[:,i:i+int(time_window/h)])/(time_window*N_I) for i in range(n_timesteps-int(time_window/h))]
m_E_array=[10*np.sum(ST_E[:,i:i+int(time_window/h)])/(time_window*N_E) for i in range(n_timesteps-int(time_window/h))]

#plots population average versus time
axes[0,1].plot(np.linspace(0,len(m_I_array)*h,len(m_I_array)),m_I_array,c='blue',label='Inhibition')
axes[0,1].plot(np.linspace(0,len(m_I_array)*h,len(m_I_array)),m_E_array,c='red',label='External Excitation')
axes[0,1].set_xlabel('time')
axes[0,1].set_ylabel('population firing rate')
axes[0,1].legend()




def acf(x, max_lag):
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    mid = result.size // 2
    acf = (np.std(x)**2)*result[mid:mid + max_lag + 1] / result[mid]  # Normalize
    return acf
modulus_latent=x_1**2+x_2**2
time_window=0.6
mean_V=[np.average(V_array_passive[:,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
axes[1,1].scatter(np.linspace(0,0.09*n_timesteps*h,len(mean_V[-int(0.9*len(mean_V)):])), mean_V[-int(0.9*len(mean_V)):], c=modulus_latent[-int(0.9*len(mean_V)):])
#plt.plot(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), fsin(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)))**2-7)
axes[1,1].set_xlabel('time')
axes[1,1].set_ylabel('average subthreshold potential')
axes[1,1].legend()

m_array=[10*np.sum(ST[:,i:i+int(time_window/h)])/(time_window*(N_E+N_I)) for i in range(n_timesteps-int(time_window/h))]
axes[1,2].plot(np.linspace(0,h*3800,3801),acf(m_array,3800),c='brown',label='population firing rate')
axes[1,2].plot(np.linspace(0,h*3800,3801),acf(mean_V,3800),c='#dab20c',label='population subthreshold potential')
axes[1,2].set_xlabel('time lag')
axes[1,2].set_ylabel('time-lagged Pearson autocorrelation')
axes[1,2].legend()




axes[1,0].plot(x_1,x_2,c='blue')
axes[1,0].plot(input_1,input_2,c='#4c1130')
list_indices=[0,1000,2000,3000,4000,5000,6000,7000,8000,9000]
axes[1,0].plot(x_1[list_indices],x_2[list_indices],c='blue',marker='o',linestyle='',label='simulation')
axes[1,0].plot(input_1[list_indices], input_2[list_indices], c='#4c1130',marker='x',linestyle='',label='theory')
axes[1,0].set_xlabel('time')
axes[1,0].set_ylabel('latent variable')
axes[1,0].legend(loc='upper right')

plt.tight_layout()
plt.show()

print(x_1[0],x_2[0])


