import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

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


colormap_list=['#f3cc26','orange','brown','maroon','black']
m_I_list=[]
mean_V_list=[]
for xd in range(5):
    input=6*xd*np.ones(n_timesteps)
    for i in np.arange(1, n_timesteps):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext*input[i])*h+np.dot(J_rec,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))
        ST_I[:, i] = (threshold < V_array[:, i]).astype(int)

    for i in np.arange(1, n_timesteps):
        V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext*input[i])*h+np.dot(J_rec-np.eye(N_I)*(V_reset-threshold)*tau,ST_I[:, i-1])+np.dot(J_ext, ST_X[:, i-1]))

    mean_V=[np.average(V_array_passive[:,i:i+int(0.3/h)])for i in range(n_timesteps-int(0.3/h))]
    mean_V_list.append(mean_V)
    m_I_vec=np.sum(ST_I,axis=1)/(h*n_timesteps)
    m_I_list.append(m_I_vec)
    
#plots the figure   
fig = plt.figure(figsize=(15, 8))
gs = gridspec.GridSpec(2, 2, width_ratios=[2, 3])  # 2 rows, 2 columns
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[:, 1])
axins = inset_axes(ax3, width="30%", height="30%", loc='center')  # Inset size and location
ax2.plot(np.arange(5),np.mean(np.array(m_I_list),axis=1),c='brown',label='firing rate mean',linewidth=3)
ax2.plot(np.arange(5),np.std(np.array(m_I_list),axis=1),c='green',label='firing rate standard deviation',linewidth=3)
for xd in range(5):
    ax1.plot(h*np.arange(len(mean_V_list[xd])),mean_V_list[xd],color=colormap_list[xd],linewidth=3)
    ax2.scatter([xd,xd],[np.mean(np.array(m_I_list),axis=1)[xd],np.std(np.array(m_I_list),axis=1)[xd]],c=colormap_list[xd],marker='s',s=130)
    sns.kdeplot(m_I_list[xd],clip=(0,13),color=colormap_list[xd], ax=ax3,label=f'{xd} u',linewidth=5.3)
    ax3.plot([np.mean(np.array(m_I_list),axis=1)[xd],np.mean(np.array(m_I_list),axis=1)[xd]+0.01],[0,0.7],color=colormap_list[xd],linewidth=2.8)
    axins.plot([np.mean(np.array(m_I_list),axis=1)[xd],np.mean(np.array(m_I_list),axis=1)[xd]+0.001],[0.3,0.5],color=colormap_list[xd],linewidth=5)
ax3.set_xlabel('firing rate')
ax2.set_xlabel('external input strength')
ax1.set_xlabel('time')
ax2.set_ylabel('firing rate')
ax1.set_ylabel('average population potential')
ax2.set_xticks([0,1,2,3,4])
axins.plot([0.8,0.89],[0.3,0.4],c='white')
axins.plot([1.4,1.5],[0.3,0.4],c='white')
axins.set_title('mean firing rates')
#axins.set_xticks([])
axins.set_yticks([])
ax3.set_ylim(0,0.7)
ax2.legend()
ax3.legend(title='external input strength',fontsize=20)
plt.tight_layout()

plt.show()
    














