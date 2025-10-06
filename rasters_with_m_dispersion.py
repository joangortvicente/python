# -*- coding: utf-8 -*-
"""
Created on Thu Oct  2 14:10:47 2025

@author: Usuario
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the basic parameters of the network
K=633
N_I = 2300
N_E =2300
N_X=2300

n_timesteps = 5030
h = 0.04
threshold =28
V_reset = -3
spike_max = 15  # maximum voltge
tau = 1.5
lamb=1

xd=np.sqrt(tau)*3.3
J_IX = 1.4*xd
J_EX = 0.913*xd
J_EE = 3*xd
J_EI = -9*xd
J_IE = 6*xd
J_II = -15*xd

resting_potentials=0*np.hstack((5*np.ones(N_E),10*np.ones(N_I)))

V_0 = np.random.normal(0, 10, N_I+N_E)+resting_potentials # Initial conditions
std_b_ext = 9.38
b_ext_1=np.random.normal(0,std_b_ext,N_E+N_I)
b_ext_2=np.random.normal(0,std_b_ext,N_E+N_I)
N_scatter=653
b_ext_1[:N_scatter]=6.7*np.cos(np.linspace(0,2*3.141592,N_scatter))
b_ext_2[:N_scatter]=-6.7*np.sin(np.linspace(0,2*3.141592,N_scatter))
b_ext_1[N_I:N_I+N_scatter]=6.7*np.cos(np.linspace(0,2*3.141592,N_scatter))
b_ext_2[N_I:N_I+N_scatter]=-6.7*np.sin(np.linspace(0,2*3.141592,N_scatter))

V_0=V_0+3*b_ext_1+3*b_ext_2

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
new_matrix=J-np.eye(N_I+N_E)*(V_reset-threshold)*tau

###
data=(1/J_EX)*(m_X[:N_E]-1*np.sqrt(K)*J_EX*np.ones(N_E))
plt.hist(data,density=True)
plt.plot(np.linspace(-3,3,100),(1/(np.sqrt(2*3.141592)))*np.exp(-np.linspace(-3,3,100)**2/2))
plt.show()
###

V_arraysE=[]
V_arraysI=[]
time_window=0.5

V_0 = np.random.normal(0, 10, N_I+N_E)+resting_potentials # Initial conditions
V_0=V_0+3*b_ext_1+3*b_ext_2
# sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I+N_E, n_timesteps))
#V_array_passive = np.zeros((N_I, n_timesteps))
ST = np.zeros((N_I+N_E, n_timesteps))
V_array[:, 0] = V_0
t_bound=0.01*h*n_timesteps
time_array_rasters=np.linspace(0,t_bound,n_timesteps)
    
input_1=1*(2.53*np.cos(6*time_array_rasters)+np.sin(6*time_array_rasters))
input_2=1*(2.53*np.cos(6*time_array_rasters)-np.sin(6*time_array_rasters))
    
V_array_passive = np.zeros((N_I+N_E, n_timesteps))
V_array_passive[:,0]=V_0
for i in tqdm(np.arange(1, n_timesteps)):
     V_array[:, i] = V_array[:, i-1] +(1/tau)*((-lamb*V_array[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
     ST[:, i] = (threshold < V_array[:, i]).astype(int)
 
     
# computes the spiketime arrays sorted for various conditions
shufled_indices=np.random.permutation(np.arange(0,N_scatter))
print(shufled_indices)
list_spiketimes_shufled=[0.01*h*np.where(ST[i,-int(0.97*n_timesteps):]==1)[0] for i in shufled_indices]
phase_indices=np.concatenate((np.arange(N_scatter-83,N_scatter),np.arange(N_scatter-83)))
list_spiketimes_phase=[0.01*h*np.where(ST[i,-int(0.97*n_timesteps):]==1)[0] for i in phase_indices]
rates=np.sum(ST[0*N_scatter:1*N_scatter,-int(0.97*n_timesteps):],axis=1)/t_bound
sorted_indices=np.argsort(rates)
list_spiketimes_rate=[0.01*h*np.where(ST[0*N_scatter+i,-int(0.97*n_timesteps):]==1)[0]for i in sorted_indices]

#plots the figure with the three scatter plots
hmodulus=100*np.sqrt(input_1**2+input_2**2)
fig, axes = plt.subplots(1,3, figsize=(30, 6)) 

for i in range(N_scatter):
    axes[0].scatter(list_spiketimes_shufled[i],i*np.ones(len(list_spiketimes_shufled[i])),color='black', s=5)
for i in range(N_scatter):
    axes[1].scatter(list_spiketimes_phase[i],i*np.ones(len(list_spiketimes_phase[i])),color='black',s=5)
for i in range(N_scatter):
    axes[2].scatter(list_spiketimes_rate[i],i*np.ones(len(list_spiketimes_rate[i])),color='black',s=5)
#axes[2].plot(time_array,hmodulus)
axes[0].set_title('Shuffled',fontsize=20)
axes[1].set_title('Sorted by Phase',fontsize=20)
axes[2].set_title('Sorted by Rate',fontsize=20)
axes[0].set_xlabel('time',fontsize=16)
axes[1].set_xlabel('time',fontsize=16)
axes[2].set_xlabel('time',fontsize=16)
axes[0].set_ylabel('neurons',fontsize=16)
axes[1].set_ylabel('neurons',fontsize=16)
axes[2].set_ylabel('neurons',fontsize=16)
axes[0].set_yticks([])
axes[1].set_yticks([])
axes[2].set_yticks([])
fig.savefig(r'C:\Users\Usuario\Desktop\Treball_hehe\Figures\Rasters.png')
plt.show()


#figura sortejada per fase per la última figura
fig, axes = plt.subplots(figsize=(13,10)) 

for i in range(N_scatter):
    axes.scatter(list_spiketimes_phase[i],i*np.ones(len(list_spiketimes_phase[i])),color='black',s=5)
axes.axis('off')
fig.savefig(r'C:\Users\Usuario\Desktop\python\figures_amitges\Rasters_ultimafigura.png')
plt.show()
