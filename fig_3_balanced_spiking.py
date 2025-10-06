import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

N_I = 1500
N_X = 1300
K =600
n_timesteps = 2000
h = 0.005
threshold = 5
V_reset = -50
spike_max = 60 #maximum voltge
m_X = 1.5
tau = 0.05
J_IX = 3
J_II = -3
std_b_ext=38
b_ext=np.random.normal(0,std_b_ext,N_I)
b_ext[3]=33

J_ext = np.random.binomial(1, K/N_X, (N_I, N_X))*J_IX/np.sqrt(K)
J_rec = np.random.binomial(1, K/N_I, (N_I, N_I))*J_II/np.sqrt(K)+np.eye(N_I)*(V_reset-threshold)*tau
V_3_series=[]

#sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I, n_timesteps))
V_array_passive = np.zeros((N_I, n_timesteps))
ST_I = np.zeros((N_I, n_timesteps))
input=1*np.concatenate([np.zeros(1000), np.ones(1000)])

for xd in range(7):
    ST_X = np.random.binomial(1, m_X*h, (N_X, n_timesteps))
    V_0 = np.random.normal(-0, 0.1, N_I) #Initial conditions
    V_array[:, 0] = V_0
    for i in np.arange(1, n_timesteps):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
        ST_I[:, i] = (threshold < V_array[:, i]).astype(int)

    for i in np.arange(1, n_timesteps):
        V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext*input[i])*h+np.dot(J_rec-np.eye(N_I)*(V_reset-threshold)*tau,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
    time_window=0.5
    V_passive_3=[np.average(V_array_passive[3,i:i+int(time_window/h)]) for i in range(n_timesteps-int(time_window/h))]
    V_3_series.append(V_passive_3)

time_window=0.5
m_I_array=[np.sum(ST_I[:,i:i+int(time_window/h)])/(time_window*N_I) for i in range(n_timesteps-int(time_window/h))]
m_X_array=[np.sum(ST_X[:,i:i+int(time_window/h)])/(time_window*N_X) for i in range(n_timesteps-int(time_window/h))]


time_window=0.5
mean_V=[np.average(V_array_passive[:,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
plt.scatter(np.linspace(0,0.9*n_timesteps*h,int(0.9*n_timesteps)), mean_V[-int(0.9*n_timesteps):], c=input[-int(0.9*n_timesteps):])
plt.show()

#plots population average versus time
plt.plot(np.linspace(0,n_timesteps*h,n_timesteps-int(time_window/h))[-int(0.9*n_timesteps):],m_I_array[-int(0.9*n_timesteps):],c='blue')
plt.plot(np.linspace(0,n_timesteps*h,n_timesteps-int(time_window/h))[-int(0.9*n_timesteps):],m_X_array[-int(0.9*n_timesteps):],c='red')
plt.show()



plt.plot(np.linspace(0,int(0.9*n_timesteps)*h,int(0.9*n_timesteps)),np.dot(b_ext,V_array_passive)[-int(0.9*n_timesteps):]/(N_I*std_b_ext**2))
plt.plot(np.linspace(0,int(0.9*n_timesteps)*h,int(0.9*n_timesteps)),input[-int(0.9*n_timesteps):])
plt.show()

V_3_mean=np.mean(np.array(V_3_series),axis=0)
V_3_std=np.std(np.array(V_3_series),axis=0)

plt.fill_between(np.linspace(0,int((n_timesteps-time_window/h))*h,int(0.9*(n_timesteps-time_window/h))), V_3_mean[-int(0.9*len(V_3_mean)):]+V_3_std[-int(0.9*len(V_3_mean)):], V_3_mean[-int(0.9*len(V_3_mean)):]-V_3_std[-int(0.9*len(V_3_mean)):],color='lightblue')
#plt.errorbar(np.linspace(0,int((n_timesteps-time_window/h))*h,int((n_timesteps-time_window/h))),V_3_mean,V_3_std,color='black')
plt.plot(np.linspace(0,int((n_timesteps-time_window/h))*h,int(0.9*(n_timesteps-time_window/h))), V_passive_3[-int(0.9*len(V_3_mean)):])
plt.show()

withoutarr= np.std(np.array(V_3_series)[:,:100],axis=1)
witharr= np.std(np.array(V_3_series)[:,-100:],axis=1)

plt.scatter([0],[4.5],c='white')
for i in range(len(witharr)):
    plt.plot([1,2],[withoutarr[i],witharr[i]],c='blue')
plt.scatter([3],[4.5],c='white')
plt.scatter(np.ones(len(withoutarr)),withoutarr,c='blue')
plt.scatter(2*np.ones(len(witharr)),witharr,c='blue')
#plt.errorbar(1,np.mean(withoutarr),np.std(withoutarr),c='black')
#plt.errorbar(2,np.mean(witharr),np.std(witharr),c='black')
plt.show()

p_value=stats.ttest_rel(witharr,withoutarr)[1]
print(f'paired t-test p value = {p_value}')




