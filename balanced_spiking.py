import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns




#Define the basic parameters of the network
N_I = 1500
N_X = 1500
K =330
n_timesteps = 4000
h = 0.003
threshold = 5
V_reset = -50
spike_max = 60 #maximum voltge
m_X = 1.5
tau = 0.02
J_IX = 1
J_II = -3
V_0 = np.random.normal(-0, 0.1, N_I) #Initial conditions
b_ext=np.random.normal(0,7,N_I)
#define sparse connectivity matrices and external Poisson spiketrains
ST_X = np.random.binomial(1, m_X*h, (N_X, n_timesteps))
J_ext = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_rec = np.random.binomial(1, K/N_I, (N_I, N_I))*J_II/np.sqrt(K)+np.eye(N_I)*(V_reset-threshold)*tau

#sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I, n_timesteps))
V_array_passive = np.zeros((N_I, n_timesteps))
ST_I = np.zeros((N_I, n_timesteps))
V_array[:, 0] = V_0
input=1*np.concatenate([np.zeros(2000), np.ones(2000)])
#applies Newton method with the connectivities
for i in np.arange(1, n_timesteps):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
    ST_I[:, i] = (threshold < V_array[:, i]).astype(int)

for i in np.arange(1, n_timesteps):
    V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext*input[i])*h+np.dot(J_rec-np.eye(N_I)*(V_reset-threshold)*tau,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))

#rearanges the voltages so to add them action potentials
V_array += (spike_max*np.ones((N_I, n_timesteps))-V_array)*ST_I

#plots voltages
plt.plot(np.linspace(0,0.06*n_timesteps*h,int(0.06*n_timesteps)), V_array[0, -int(0.9*n_timesteps):-int(0.84*n_timesteps)])
plt.plot(np.linspace(0,0.06*n_timesteps*h,int(0.06*n_timesteps)), V_array[1, -int(0.9*n_timesteps):-int(0.84*n_timesteps)])
plt.show()

time_window_V=0.3
smooth_V_array = np.array([
    np.mean(V_array[:, i:i + int(time_window_V/h)], axis=1)
    for i in range(n_timesteps - int(time_window_V/h))
]).T
plt.plot(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), smooth_V_array[0, -int(0.9*n_timesteps):])
plt.plot(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), smooth_V_array[1, -int(0.9*n_timesteps):])
plt.show()
plt.plot(V_array[0, -int(0.9*n_timesteps):-int(0.7*n_timesteps)],V_array[1, -int(0.9*n_timesteps):-int(0.7*n_timesteps)])
plt.show()
plt.plot(smooth_V_array[0, -int(0.9*n_timesteps):-int(0.7*n_timesteps)],smooth_V_array[1, -int(0.9*n_timesteps):-int(0.7*n_timesteps)])
plt.show()

#plots some spike trains
for i in range(10):
    spikes_I = h*np.where(ST_I[i, -int(0.9*n_timesteps):-int(0.8*n_timesteps)]==1)[0]
    spikes_X = h*np.where(ST_X[i, -int(0.9*n_timesteps):-int(0.8*n_timesteps)]==1)[0]
    plt.scatter(spikes_I, (10 + i) * np.ones(len(spikes_I)), c='blue')
    plt.scatter(spikes_X, i * np.ones(len(spikes_X)), c='red')
plt.show()

#computes population averages with a given time window
time_window=0.5
m_I_array=[np.sum(ST_I[:,i:i+int(time_window/h)])/(time_window*N_I) for i in range(n_timesteps-int(time_window/h))]
m_X_array=[np.sum(ST_X[:,i:i+int(time_window/h)])/(time_window*N_X) for i in range(n_timesteps-int(time_window/h))]

#plots population average versus time
plt.plot(np.linspace(0,n_timesteps*h,n_timesteps-int(time_window/h)),m_I_array,c='blue')
plt.plot(np.linspace(0,n_timesteps*h,n_timesteps-int(time_window/h)),m_X_array,c='red')
plt.show()

#computes and plots histograms for the firing rate distributions
m_I_individual_array=np.sum(ST_I,axis=1)/(n_timesteps*h)
#histogram_array=np.histogram(m_I_individual_array,70,(0,10))[0]/N_I
#indices_hist=np.where(histogram_array!=0)[0]
#histogram_array=histogram_array[indices_hist] #the previous two steps are to eliminate 0 counts in the histograms...
#plt.plot(np.linspace(0,10,len(histogram_array)),histogram_array)
#plt.show()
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

def fsin(x):
    return 0.9*np.sin(x-0.3)**2
time_window=0.5
mean_V=[np.average(V_array_passive[:,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
plt.scatter(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), mean_V[-int(0.9*n_timesteps):], c=fsin(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps))))
#plt.plot(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), fsin(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)))**2-7)
plt.show()


def acf(x, max_lag):
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    mid = result.size // 2
    acf = (np.std(x)**2)*result[mid:mid + max_lag + 1] / result[mid]  # Normalize
    return acf


plt.plot(np.linspace(0,h*3800,3801),acf(m_I_array,3800))
plt.show()
plt.plot(np.linspace(0,h*3800,3801),acf(mean_V,3800))
plt.show()

plt.plot(np.linspace(0,h*3800,3801),acf(m_I_array,3800))
plt.plot(np.linspace(0,h*3800,3801),acf(mean_V,3800))
plt.show()

#plt.plot(np.linspace(0,h*3800,3801),acf(m_I_array,3800)/acf(m_I_array,3800)[0])
#plt.plot(np.linspace(0,h*3800,3801),acf(mean_V,3800)/acf(mean_V,3800)[0])
#plt.show()

plt.plot(np.linspace(0,n_timesteps*h,n_timesteps),np.dot(b_ext,V_array_passive)/(N_I))
plt.plot(np.linspace(0,n_timesteps*h,n_timesteps),5**2*np.sin(np.linspace(0,n_timesteps*h,n_timesteps)))
plt.show()
print(np.std(mean_V)**2)

time_window=0.5
V_passive_3=[np.average(V_array_passive[3,i:i+int(time_window/h)]) for i in range(n_timesteps-int(time_window/h))]
plt.plot(np.linspace(0,int(0.9*len(V_passive_3))*h,int(0.9*len(V_passive_3))),V_passive_3[-int(0.9*len(V_passive_3)):])
plt.show()
print(np.std(V_passive_3[:1800]))
print(np.std(V_passive_3[-1800:]))