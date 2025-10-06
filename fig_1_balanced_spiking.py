import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns




#Define the basic parameters of the network
N_I = 2000
N_X = 830
K =438
n_timesteps = 4000
h = 0.005
threshold = 10
V_reset = -10
spike_max = 30 #maximum voltge
m_X = 1
tau = 0.2
J_IX = 3
J_II = -3
V_0 = np.random.normal(-0, 0.1, N_I) #Initial conditions
std_b_ext=13.8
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
input=np.sin(h*np.arange(n_timesteps))
#applies Newton method with the connectivities
for i in np.arange(1, n_timesteps):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
    ST_I[:, i] = (threshold < V_array[:, i]).astype(int)

for i in np.arange(1, n_timesteps):
    V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext*input[i])*h+np.dot(J_rec-np.eye(N_I)*(V_reset-threshold)*tau,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))

#rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I, n_timesteps))-V_array)*ST_I


#begin plotting the figure
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

#plots voltages
axes[0,0].plot(np.linspace(0,2,int(2/h)), V_array[3,:int(2/h)],c='#f3cc26')
axes[0,0].plot(np.linspace(0,2,int(2/h)), V_array[1998,:int(2/h)],c='#dab20c')
axes[0,0].plot(np.linspace(0,2,int(2/h)),threshold*np.ones(int(2/h)),linestyle='--',color='gray')
axes[0,0].set_xlabel('time')
axes[0,0].set_ylabel('voltage')




#plots some spike trains
for i in range(15):
    spikes_I = h*np.where(ST_I[i, -int(0.9*n_timesteps):-int(0.7*n_timesteps)]==1)[0]
    spikes_X = h*np.where(ST_X[i, -int(0.9*n_timesteps):-int(0.7*n_timesteps)]==1)[0]
    axes[0,2].scatter(spikes_I, (15 + i) * np.ones(len(spikes_I)), c='blue')
    axes[0,2].scatter(spikes_X, i * np.ones(len(spikes_X)), c='red')

axes[0,2].set_xlabel('time')
axes[0,2].set_ylabel('neurons')
axes[0,2].set_yticks([])


#computes population averages with a given time window
time_window=0.4
m_I_array=[np.sum(ST_I[:,i:i+int(time_window/h)])/(time_window*N_I) for i in range(n_timesteps-int(time_window/h))]
m_X_array=[np.sum(ST_X[:,i:i+int(time_window/h)])/(time_window*N_X) for i in range(n_timesteps-int(time_window/h))]

#plots population average versus time
axes[0,1].plot(np.linspace(0,len(m_I_array)*h,len(m_I_array)),m_I_array,c='blue',label='Inhibition')
axes[0,1].plot(np.linspace(0,len(m_I_array)*h,len(m_I_array)),m_X_array,c='red',label='External Excitation')
axes[0,1].set_xlabel('time')
axes[0,1].set_ylabel('population firing rate')
axes[0,1].legend()




def acf(x, max_lag):
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    mid = result.size // 2
    acf = (np.std(x)**2)*result[mid:mid + max_lag + 1] / result[mid]  # Normalize
    return acf

mean_V=[np.average(V_array_passive[:,i:i+int(0.3/h)])for i in range(n_timesteps-int(0.3/h))]
axes[1,1].scatter(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), mean_V[-int(0.9*n_timesteps):], c=np.dot(b_ext,V_array_passive)[-int(0.9*n_timesteps):]**2/(N_I*std_b_ext**2))
#plt.plot(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), fsin(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)))**2-7)
axes[1,1].set_xlabel('time')
axes[1,1].set_ylabel('average subthreshold potential')
axes[1,1].legend()


axes[1,2].plot(np.linspace(0,h*3800,3801),acf(m_I_array,3800)/acf(m_I_array,3800)[0],c='brown',label='population firing rate')
axes[1,2].plot(np.linspace(0,h*3800,3801),acf(mean_V,3800)/acf(mean_V,3800)[0],c='#dab20c',label='population subthreshold potential')
axes[1,2].set_xlabel('time lag')
axes[1,2].set_ylabel('time-lagged Pearson autocorrelation')
axes[1,2].legend()




axes[1,0].plot(np.linspace(0,n_timesteps*h,n_timesteps),np.dot(b_ext,V_array_passive)/(N_I*std_b_ext**2),c='blue')
axes[1,0].plot(np.linspace(0,n_timesteps*h,n_timesteps),np.sin(h*np.arange(n_timesteps)-tau*np.ones(n_timesteps)),c='#4c1130')
list_indices=[0,500,1000,1500,2000,2500,3000,3500,3999]
axes[1,0].plot(np.linspace(0,n_timesteps*h,9),np.dot(b_ext,V_array_passive)[list_indices]/(N_I*std_b_ext**2),c='blue',marker='o',linestyle='',label='simulation')
axes[1,0].plot(np.linspace(0,n_timesteps*h,9),np.sin(h*np.arange(n_timesteps)-tau*np.ones(n_timesteps))[list_indices],c='#4c1130',marker='x',linestyle='',label='theory')
axes[1,0].set_xlabel('time')
axes[1,0].set_ylabel('latent variable')
axes[1,0].legend(loc='upper right')

plt.tight_layout()
plt.show()


#computes and plots histograms for the firing rate distributions
m_I_individual_array=np.sum(ST_I,axis=1)/(n_timesteps*h)
sns.kdeplot(m_I_individual_array,clip=(0,np.inf))
plt.plot([np.mean(m_I_individual_array),np.mean(m_I_individual_array)+0.01],[0,0.45])
plt.show()


#computes and plots some inter spike intervals distributions
def ISI(i):
    spike_times=np.where(ST_I[i,:]==1)[0]
    if len(spike_times)<2:
        return np.array([])
    return h*np.diff(spike_times)


for k in range(3):
    if 10<len(ISI(k)):
        sns.kdeplot(ISI(k),clip=(0,np.inf))
plt.show()

print(b_ext)