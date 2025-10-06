import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define the basic parameters of the network
N_I = 3000
N_E = 3000
N_X = 2930
n_timesteps = 6000
h = 0.02
threshold =18
V_reset = -3
spike_max = 15  # maximum voltge
tau = 2.5
lamb=1
K=833
xd=np.sqrt(tau)*3.3
J_IX = 2.4*xd
J_EX = 1.5*xd
J_EE = 3*xd
J_EI = -9*xd
J_IE = 6*xd
J_II = -15*xd

resting_potentials=0*np.hstack((15*np.ones(N_E),17*np.ones(N_I)))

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


# sets the matrices that will store voltages and spikes to zero before the loop
V_array = np.zeros((N_I+N_E, n_timesteps))
#V_array_passive = np.zeros((N_I, n_timesteps))
ST = np.zeros((N_I+N_E, n_timesteps))
V_array[:, 0] = V_0
t_bound=0.1*h*n_timesteps
time_array=np.linspace(0,t_bound,n_timesteps)
    
input_1=3*np.cos(time_array)+np.sin(time_array)
input_2=3*np.cos(time_array)-np.sin(time_array)
    
V_array_passive = np.zeros((N_I+N_E, n_timesteps))
V_array_passive[:,0]=V_0
for i in tqdm(np.arange(1, n_timesteps)):
    V_array[:, i] = V_array[:, i-1] +(1/tau)*((-lamb*V_array[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
    ST[:, i] = (threshold < V_array[:, i]).astype(int)
    V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-lamb*V_array_passive[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(new_matrix,ST[:, i-1]))
time_window=1
mean_V_E=[np.average(V_array_passive[:N_E,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
mean_V_I=[np.average(V_array_passive[-N_I:,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
m_E_array=[100*np.sum(ST[:N_E,i:i+int(time_window/h)])/(time_window*(N_E)) for i in range(n_timesteps-int(time_window/h))]
m_I_array=[100*np.sum(ST[-N_I:,i:i+int(time_window/h)])/(time_window*(N_I)) for i in range(n_timesteps-int(time_window/h))]



J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
externals=np.array([J_EX,J_IX])
ms=np.dot(np.linalg.inv(J_block),externals)
print(np.dot(J_block,np.array([1,2])))
print(ms)

def acf(x, max_lag):
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    mid = result.size // 2
    acf = (np.std(x)**2)*result[mid:mid + max_lag + 1] / result[mid]  # Normalize
    return acf

K_array=[3, 10, 30,  330]
def color_m(i):
    if i==0:
        return '#FCC6BB'
    elif i==1:
        return '#FAA18F'
    elif i==2:
        return '#F87C63'
    elif i==3:
        return '#F4320B'

def color_m(i):
    if i==0:
        return '#FFB3A3'  # more saturated than #FCC6BB
    elif i==1:
        return '#FF8569'  # more saturated than #FAA18F
    elif i==2:
        return '#FF5733'  # more saturated than #F87C63
    elif i==3:
        return '#E62E00'  # more saturated than #F4320B


def color_V(i):
    if i==0:
        return '#FCEDBB'
    elif i==1:
        return '#FAE18F'
    elif i==2:
        return '#F8D563'
    elif i==3:
        return '#F4BD0B'
    
def color_V(i):
    if i==0:
        return '#FFE680'  # more saturated than #FCEDBB
    elif i==1:
        return '#FFD24D'  # more saturated than #FAE18F
    elif i==2:
        return '#FFC107'  # more saturated than #F8D563
    elif i==3:
        return '#E6AC00'  # more saturated than #F4BD0B
    
def legend_m(i):
    if i==0:
        return 'global rates, K=3'
    else:
        return f'K={K_array[i]}'

def legend_V(K):
    if i==0:
        return 'global subthreshold potentials, K=3'
    else:
        return f'K={K_array[i]}'

V_autocorrelations=[]
m_autocorrelations=[] 
for K in tqdm(K_array):
    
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
    
    # sets the matrices that will store voltages and spikes to zero before the loop
    V_array = np.zeros((N_I+N_E, n_timesteps))
    #V_array_passive = np.zeros((N_I, n_timesteps))
    ST = np.zeros((N_I+N_E, n_timesteps))
    V_array[:, 0] = V_0
    t_bound=0.1*h*n_timesteps
    time_array=np.linspace(0,t_bound,n_timesteps)
    
    input_1=3*np.cos(time_array)+np.sin(time_array)
    input_2=3*np.cos(time_array)-np.sin(time_array)
    
    V_array_passive = np.zeros((N_I+N_E, n_timesteps))
    V_array_passive[:,0]=V_0
    for i in np.arange(1, n_timesteps):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-lamb*V_array[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
        ST[:, i] = (threshold < V_array[:, i]).astype(int)
        V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-lamb*V_array_passive[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(new_matrix,ST[:, i-1]))
    time_window=0.6
    mean_V=[np.average(V_array_passive[:,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
    m_array=[10*np.sum(ST[:,i:i+int(time_window/h)])/(time_window*(N_E+N_I)) for i in range(n_timesteps-int(time_window/h))]
    V_autocorrelations.append(acf(mean_V,5800))
    m_autocorrelations.append(acf(m_array,5800))

v_E_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_E_array.npy')
v_I_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_I_array.npy')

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
input_1_corrected=1*(3*np.cos(0.6*(time_array-tau*np.ones(len(time_array))))+np.sin(0.6*(time_array-tau*np.ones(len(time_array)))))
input_2_corrected=1*(3*np.cos(0.6*(time_array-tau*np.ones(len(time_array))))-np.sin(0.6*(time_array-tau*np.ones(len(time_array)))))
hmodulus=np.sqrt(1*input_1_corrected**2+1*input_2_corrected**2)


fig,axes= plt.subplots(2, 2, figsize=(20, 10))

axes[0,0].scatter(time_array[-len(mean_V_E):],mean_V_E, c=input_1[-len(mean_V_E):]**2+input_2[-len(mean_V_E):]**2)
axes[0,0].set_xlabel('time')
axes[0,0].set_ylabel('mean voltage')
#sc=axes[0,0].scatter(time_array[-len(mean_V_E):],mean_V_E, c=input_1[-len(mean_V_E):]**2+input_2[-len(mean_V_E):]**2)
#fig.colorbar(sc, label='population subthreshold voltages')
axes[0,0]=axes[0,0].twinx()
axes[0,0].plot([0.5,12.5],[10,10],color='lightcoral', linewidth=3.8)
axes[0,0].plot(time_array[-len(m_E_array):],m_E_array,color='red', label='population rates')
axes[0,0].set_ylabel('mean rates')
axes[0,0].set_yticks(np.arange(0,35,5))
axes[0,0].set_title('E population averages')


#axes[0,0].legend()

axes[0,1].scatter(time_array[-len(mean_V_I):],mean_V_I, c=input_1[-len(mean_V_I):]**2+input_2[-len(mean_V_I):]**2, label='population subthreshold voltages')
axes[0,1].set_xlabel('time')
axes[0,1].set_ylabel('mean voltage')
axes[0,1]=axes[0,1].twinx()
axes[0,1].plot([0.5,12.5],[20,20],color='lightblue', linewidth=3.8)
axes[0,1].plot(time_array[-len(m_E_array):],m_I_array,color='blue', label='population rates')
axes[0,1].set_ylabel('mean rates')
axes[0,1].set_yticks(np.arange(0,35,5))
axes[0,1].set_title('I population averages')
#axes[0,1].legend()

for i in range(4):
    axes[1,0].plot(np.linspace(0,0.1*h*5801,5801),V_autocorrelations[i],c=color_V(i), label=legend_V(i))

    axes[1,1].plot(np.linspace(0,0.1*h*5801,5801),m_autocorrelations[i],c=color_m(i), label=legend_m(i))

    #axes[1,0].plot(0.5*np.arange(12),V_autocorrelations[i][500*np.arange(12)], marker='s', linestyle='',c=color_V(i))
    #axes[1,1].plot(0.5*np.arange(12),m_autocorrelations[i][500*np.arange(12)],marker='s', linestyle='',c=color_m(i))

axes[1,0].set_xlabel('time lag')
axes[1,0].set_ylabel('time-lagged autocorrelation')
axes[1,0].legend()
axes[1,0].set_title('subthreshold potentials autocorreations')

axes[1,1].set_xlabel('time lag')
axes[1,1].set_ylabel('time-lagged autocorrelation')
axes[1,1].legend()
axes[1,1].set_title('global rates autocorreations')
    

plt.show()