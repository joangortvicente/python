# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 13:26:44 2025

@author: Usuario
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the basic parameters of the network
N_I = 8300
N_E =8300


n_timesteps = 3000
h = 0.04
threshold =28
V_reset = -0
spike_max = 15  # maximum voltge
tau = 1.5
lamb=1
K=1633

N_X=8300
xd=np.sqrt(tau)*3.3
J_IX = 2.4*xd
J_EX = 1.5*xd
J_EE = 3*xd
J_EI = -9*xd
J_IE = 6*xd
J_II = -15*xd

resting_potentials=0*np.hstack((5*np.ones(N_E),10*np.ones(N_I)))

V_0 = np.random.normal(0, 10, N_I+N_E)+resting_potentials # Initial conditions
std_b_ext = 9.38
b_ext_1=np.random.normal(0,std_b_ext,N_E+N_I)
b_ext_2=np.random.normal(0,std_b_ext,N_E+N_I)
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
n_trials=1
for j in range(n_trials):
    V_0 = np.random.normal(0, 10, N_I+N_E)+resting_potentials # Initial conditions
    V_0=V_0+3*b_ext_1+3*b_ext_2
    # sets the matrices that will store voltages and spikes to zero before the loop
    V_array = np.zeros((N_I+N_E, n_timesteps))
    #V_array_passive = np.zeros((N_I, n_timesteps))
    ST = np.zeros((N_I+N_E, n_timesteps))
    V_array[:, 0] = V_0
    t_bound=0.1*h*n_timesteps
    time_array=np.linspace(0,t_bound,n_timesteps)
    
    input_1=1*(3*np.cos(0.6*time_array)+np.sin(0.6*time_array))
    input_2=1*(3*np.cos(0.6*time_array)-np.sin(0.6*time_array))
    
    V_array_passive = np.zeros((N_I+N_E, n_timesteps))
    V_array_passive[:,0]=V_0
    for i in tqdm(np.arange(1, n_timesteps)):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-lamb*V_array[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
        ST[:, i] = (threshold < V_array[:, i]).astype(int)
        V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-lamb*V_array_passive[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(new_matrix,ST[:, i-1]))
    
    V_arraysE.append(np.array([np.average(V_array_passive[:N_E,i:i+int(time_window/h)],axis=1)for i in range(n_timesteps-int(time_window/h))]))
    V_arraysI.append(np.array([np.average(V_array_passive[-N_I:,i:i+int(time_window/h)],axis=1)for i in range(n_timesteps-int(time_window/h))]))

plt.plot(time_array[-int(0.95*n_timesteps):],V_array[300,-int(0.95*n_timesteps):])
plt.plot(time_array[-int(0.95*n_timesteps):],V_array_passive[300,-int(0.95*n_timesteps):])
plt.show()

m_E_array=[100*np.sum(ST[:N_E,i:i+int(time_window/h)])/(time_window*(N_E)) for i in range(n_timesteps-int(time_window/h))]
m_I_array=[100*np.sum(ST[-N_I:,i:i+int(time_window/h)])/(time_window*(N_I)) for i in range(n_timesteps-int(time_window/h))]

mean_V_E_array=np.zeros((N_E,n_timesteps-int(time_window/h)))
mean_V_I_array=np.zeros((N_I,n_timesteps-int(time_window/h)))
for i in range(n_trials):
    mean_V_E_array=mean_V_E_array+V_arraysE[i].T/n_trials
    mean_V_I_array=mean_V_I_array+V_arraysI[i].T/n_trials
print(mean_V_E_array.shape)
mean_V_E=np.average(mean_V_E_array,axis=0)
mean_V_I=np.average(mean_V_I_array,axis=0)
std_V_E=np.std(mean_V_E_array,axis=0)
std_V_I=np.std(mean_V_I_array,axis=0)

print(mean_V_E)
    
v_E_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_E_array.npy')
v_I_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_I_array.npy')
q_E_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\q_E_array.npy')
q_I_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\q_I_array.npy')

def v_E(x):
    if 0<=x<5-5/15:
        for i in range(14):
            if 0+(5/15)*i<=x<0+(5/15)*(i+1):
                return v_E_array[i]+(15/5)*(v_E_array[i+1]-v_E_array[i])*(x-(5/15)*i)
    elif 5-5/15<=x:
        i=13
        return v_E_array[i]+(15/5)*(v_E_array[i+1]-v_E_array[i])*(x-(5/15)*i)

v_E=np.vectorize(v_E, otypes=[float])

def v_I(x):
    if 0<=x<5-5/15:
        for i in range(14):
            if 0+(5/15)*i<=x<0+(5/15)*(i+1):
                return v_I_array[i]+(15/5)*(v_I_array[i+1]-v_I_array[i])*(x-(5/15)*i)
    elif 5-5/15<=x:
        i=13
        return v_I_array[i]+(15/5)*(v_I_array[i+1]-v_I_array[i])*(x-(5/15)*i)
v_I=np.vectorize(v_I, otypes=[float])
J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
J_inv=np.linalg.inv(J_block)
deltam_E=(1/np.sqrt(K))*(J_inv[0,0]*v_E_array+J_inv[0,1]*v_I_array)
deltam_I=(1/np.sqrt(K))*(J_inv[1,0]*v_E_array+J_inv[1,1]*v_I_array)
def m_E(x):
    if 0<=x<5-5/15:
        for i in range(14):
            if 0+(5/15)*i<=x<0+(5/15)*(i+1):
                return 0.1+deltam_E[i]+(15/5)*(deltam_E[i+1]-deltam_E[i])*(x-(5/15)*i)
    elif 5-5/15<=x:
        i=13
        return 0.1+deltam_E[i]+(15/5)*(deltam_E[i+1]-deltam_E[i])*(x-(5/15)*i)

m_E=np.vectorize(m_E, otypes=[float])

def m_I(x):
    if 0<=x<5-5/15:
        for i in range(14):
            if 0+(5/15)*i<=x<0+(5/15)*(i+1):
                return 0.2+deltam_I[i]+(15/5)*(deltam_I[i+1]-deltam_I[i])*(x-(5/15)*i)
    elif 5-5/15<=x:
        i=13
        return 0.2+deltam_I[i]+(15/5)*(deltam_I[i+1]-deltam_I[i])*(x-(5/15)*i)
m_I=np.vectorize(m_I, otypes=[float])

def q_E(x):
    if 0<=x<5-5/15:
        for i in range(14):
            if 0+(5/15)*i<=x<0+(5/15)*(i+1):
                return 0.1+q_E_array[i]+(15/5)*(q_E_array[i+1]-q_E_array[i])*(x-(5/15)*i)
    elif 5-5/15<=x:
        i=13
        return 0.1+q_E_array[i]+(15/5)*(q_E_array[i+1]-q_E_array[i])*(x-(5/15)*i)

q_E=np.vectorize(q_E, otypes=[float])

def q_I(x):
    if 0<=x<5-5/15:
        for i in range(14):
            if 0+(5/15)*i<=x<0+(5/15)*(i+1):
                return 0.1+q_I_array[i]+(15/5)*(q_I_array[i+1]-q_I_array[i])*(x-(5/15)*i)
    elif 5-5/15<=x:
        i=13
        return 0.1+q_I_array[i]+(15/5)*(q_I_array[i+1]-q_I_array[i])*(x-(5/15)*i)

q_I=np.vectorize(q_I, otypes=[float])


input_1_corrected=1*(3*np.cos(0.6*(time_array-(tau/np.sqrt(K))*np.ones(len(time_array))))+np.sin(0.6*(time_array-(tau/np.sqrt(K))*np.ones(len(time_array)))))
input_2_corrected=1*(3*np.cos(0.6*(time_array-(tau/np.sqrt(K))*np.ones(len(time_array))))-np.sin(0.6*(time_array-(tau/np.sqrt(K))*np.ones(len(time_array)))))
hmodulus=np.sqrt(1*input_1_corrected**2+1*input_2_corrected**2)

m_E_array_predicted=100*m_E(hmodulus[-len(m_E_array):])
m_I_array_predicted=100*m_I(hmodulus[-len(m_E_array):])

std_V_E_predicted=np.sqrt(std_b_ext**2*hmodulus**2+J_EE**2*q_E(hmodulus)+J_EI**2*q_I(hmodulus)+J_EX**2-0**2*np.ones(len(hmodulus)))
std_V_I_predicted=np.sqrt(std_b_ext**2*hmodulus**2+J_IE**2*q_E(hmodulus)+J_II**2*q_I(hmodulus)+J_IX**2-0**2*np.ones(len(hmodulus)))


fig,axes= plt.subplots(1, 2, figsize=(20, 8))

m_E_array=m_E_array[-int(0.93*n_timesteps):]
m_I_array=m_I_array[-int(0.93*n_timesteps):]

indices=np.array([400,700,1050,1350,1700,2000,2300,2600,2880])

axes[0].errorbar(time_array[-len(m_E_array):],mean_V_E[-len(m_E_array):],std_V_E[-len(m_E_array):],color='khaki',zorder=1)
axes[0].scatter([5],[0],color='khaki',s=100,label='current std')
axes[0].scatter(time_array[-len(m_E_array):],mean_V_E[-len(m_E_array):],s=30, c=input_1[-len(m_E_array):]**2+input_2[-len(m_E_array):]**2,zorder=2,label='mean currents')
axes[0].plot(time_array[-len(m_E_array):],v_E(hmodulus[-len(m_E_array):]),linewidth=4.2,color='purple')
axes[0].plot(indices*(12/3000),v_E(hmodulus[indices]),'*',markersize=15,markeredgewidth=3,color='purple')
#axes[0].plot(0.1*h*300*np.arange(1,10),v_E(hmodulus[300*np.arange(1,10)]),'x',markersize=20,color='purple')
axes[0].plot([1,12],[threshold,threshold],'--',color='gray')
axes[0].plot(time_array[-len(m_E_array):],mean_V_E[-len(m_E_array):]-std_V_E_predicted[-len(m_E_array):], color='darkkhaki')
axes[0].plot(indices*(12/3000),mean_V_E[indices]-std_V_E_predicted[indices],'*',markersize=15,markeredgewidth=3,color='darkkhaki')

axes[1].scatter(time_array[-len(m_E_array):],mean_V_I[-len(m_E_array):],s=30, c=input_1[-len(m_E_array):]**2+input_2[-len(m_E_array):]**2,zorder=2,label='mean currents')
axes[1].scatter([5],[0],color='khaki',s=100,label='current std')
axes[1].errorbar(time_array[-len(m_E_array):],mean_V_I[-len(m_E_array):],std_V_I[-len(m_E_array):],color='khaki',zorder=1)
axes[1].plot(indices*(12/3000),mean_V_I[indices]-std_V_I_predicted[indices],'*',markersize=15,markeredgewidth=3,color='darkkhaki')
axes[1].plot(time_array[-len(m_E_array):],v_I(hmodulus[-len(m_E_array):]),linewidth=4.2,color='purple')
axes[1].plot(indices*(12/3000),v_I(hmodulus[indices]),'*',markersize=15,markeredgewidth=3,color='purple')
axes[1].plot([1,12],[threshold,threshold],'--',color='gray')

axes[1].plot(time_array[-len(m_E_array):],mean_V_I[-len(m_E_array):]-std_V_I_predicted[-len(m_E_array):], color='darkkhaki')
axes[0].legend(fontsize=16,loc='lower left')
axes[1].legend(fontsize=16,loc='lower left')

axes[0].set_ylabel('synaptic currents', fontsize=16)
axes[1].set_ylabel('synaptic currents', fontsize=16)
axes[0].set_xlabel('time', fontsize=16)
axes[1].set_xlabel('time', fontsize=16)
axes[0].set_title('E population', fontsize=16)
axes[1].set_title('I population', fontsize=16)


axes[0]=axes[0].twinx()
axes[1]=axes[1].twinx()
axes[0].plot(time_array[-len(m_E_array):],m_E_array, color='red',label='mean firing rate')
axes[1].plot(time_array[-len(m_E_array):],m_I_array, color='blue',label='mean firing rate')

axes[0].plot(time_array[-len(m_E_array):],m_E_array_predicted[-len(m_E_array):], linewidth=4.2, color='lightcoral')
axes[0].plot(indices*(12/3000),m_E_array_predicted[indices],'*',markersize=15,markeredgewidth=3,color='lightcoral')
axes[1].plot(time_array[-len(m_E_array):],m_I_array_predicted[-len(m_E_array):], linewidth=4.2,color='lightblue')
axes[1].plot(indices*(12/3000),m_I_array_predicted[indices],'*',markersize=15,markeredgewidth=3,color='lightblue')


axes[0].set_ylim(-60,30)
axes[1].set_ylim(-60,40)
axes[0].set_ylabel('firing rate', fontsize=16)
axes[1].set_ylabel('firing rate', fontsize=16)


axes[0].set_yticks(np.arange(0,31,5))
axes[1].set_yticks(np.arange(0,41,5))
axes[0].legend(fontsize=16)
axes[1].legend(fontsize=16)
plt.suptitle('Relation of Synaptic Current Statistics With Population Firing Rates',fontsize=20)
plt.show()

J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
J_inv=np.linalg.inv(J_block)
deltam_E=(1/np.sqrt(K))*(J_inv[0,0]*v_E_array+J_inv[0,1]*v_I_array)
deltam_I=(1/np.sqrt(K))*(J_inv[1,0]*v_E_array+J_inv[1,1]*v_I_array)



m_E_array_predicted=100*m_E(hmodulus[-len(mean_V_E):])
m_I_array_predicted=100*m_I(hmodulus[-len(mean_V_E):])

plt.plot(time_array[-len(mean_V_E):],m_E_array[-len(mean_V_E):], color='red')
plt.plot(time_array[-len(mean_V_E):],m_I_array[-len(mean_V_E):], color='blue')

plt.plot(time_array[-len(mean_V_E):],m_E_array_predicted, color='lightcoral')
plt.plot(time_array[-len(mean_V_E):],m_I_array_predicted, color='lightblue')
plt.show()

print(v_I(0))

###
mean_V_E_array=np.mean(V_array_passive[:N_E,-2900:],axis=1)
mean_m_E_array=np.sum(ST[:N_E,-2900:],axis=1)/(h*2900)
mean_m_I_array=np.sum(ST[-N_I:,-2900:],axis=1)/(h*2900)
print(np.mean(mean_m_E_array),np.mean(mean_m_I_array))

q_E=np.mean(mean_m_E_array**2)
q_I=np.mean(mean_m_I_array**2)
real_mean_V_E_array=np.std(mean_V_E_array)
predicted_mean_V_E_array=np.sqrt(J_EE**2*q_E+J_EI**2*q_I+1*J_EX**2)
print(f'predicted={predicted_mean_V_E_array}, real={real_mean_V_E_array}')
print(q_I)
J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
externals=np.array([J_EX,J_IX])
m_E,m_I=-np.dot(np.linalg.inv(J_block),externals)
print(m_E,m_I)

#per tal que les fluctuacions espacials siguin predites eliminem termes de J_EX

fluctuations_V_E=np.array([V_array_passive[:N_E,i]-mean_V_E_array for i in range(n_timesteps)]).T
fluctuations_real=np.sqrt(h)*np.std(fluctuations_V_E[:,-2900:],axis=1)
fluctuations_predicted=np.sqrt(J_EE**2*0.1+J_EI**2*0.2)

plt.hist(fluctuations_real,bins=50,)
plt.show()
print(f'predicted={fluctuations_predicted}, reals={fluctuations_real}')

#les fluctuacions temporals son iguals en totes les neurones, pero no s'adecuen a la teoria






fig,axes= plt.subplots(1, 2, figsize=(15, 8))
mean_V_E=mean_V_E[-int(0.93*n_timesteps):]
mean_V_I=mean_V_I[-int(0.93*n_timesteps):]
m_E_array=m_E_array[-int(0.93*n_timesteps):]
m_I_array=m_I_array[-int(0.93*n_timesteps):]

mean_V_E_teoria=np.sqrt(K)*(J_EE*np.array(m_E_array)/100+J_EI*np.array(m_I_array)/100+J_EX*np.ones(len(m_E_array)))
mean_V_I_teoria=np.sqrt(K)*(J_IE*np.array(m_E_array)/100+J_II*np.array(m_I_array)/100+J_IX*np.ones(len(m_E_array)))
axes[0].scatter(time_array[-len(mean_V_E):],mean_V_E, c=input_1[-len(mean_V_E):]**2+input_2[-len(mean_V_E):]**2)

axes[0].plot(time_array[-len(m_E_array):],v_E(hmodulus[-len(m_E_array):]),color='purple')

axes[0].plot(time_array[-len(m_E_array):],mean_V_E_teoria,color='red')

axes[1].scatter(time_array[-len(mean_V_I):],mean_V_I, c=input_1[-len(mean_V_I):]**2+input_2[-len(mean_V_I):]**2)
axes[1].plot(time_array[-len(m_E_array):],mean_V_I_teoria,color='red')
axes[1].plot(time_array[-len(m_E_array):],v_I(hmodulus[-len(m_E_array):]),color='purple')

plt.show()
