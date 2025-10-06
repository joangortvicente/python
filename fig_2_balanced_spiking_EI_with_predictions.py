
#%%     
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib.gridspec as gridspec
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.image as mpimg

# %%
# Define the basic parameters of the network
K=1633
N_I = 6300
N_E =6300
N_X=6300

n_timesteps = 3000
h = 0.04
threshold =28
V_reset = -3
spike_max = 15  # maximum voltge
tau = 1.5
lamb=1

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
V_array = np.zeros((N_I+N_E, n_timesteps))
#V_array_passive = np.zeros((N_I, n_timesteps))
ST = np.zeros((N_I+N_E, n_timesteps))
V_array[:, 0] = V_0
V_array_passive = np.zeros((N_I+N_E, n_timesteps))
V_array_passive[:,0]=V_0
#Here we apply Euler method to find firing rate and V arrays

colormap_list=['#f3cc26','orange','brown','maroon','black']
m_E_list=[]
m_I_list=[]
mean_V_E_list=[]
mean_V_I_list=[]
for xd in range(5):
    input_1=1*xd*np.ones(n_timesteps)
    for i in tqdm(np.arange(1, n_timesteps),f'integration number {xd+1}'):
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext_1*input_1[i]+m_X)*h+np.dot(J,ST[:, i-1]))
        ST[:, i] = (threshold < V_array[:, i]).astype(int)
        V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-lamb*V_array_passive[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+m_X)*h+np.dot(new_matrix,ST[:, i-1]))
  

    mean_V_E=np.array([np.average(V_array_passive[:N_E,i:i+int(0.3/h)])for i in range(n_timesteps-int(0.3/h))])
    mean_V_I=np.array([np.average(V_array_passive[-N_I:,i:i+int(0.3/h)])for i in range(n_timesteps-int(0.3/h))])
    mean_V_E_list.append(mean_V_E)
    mean_V_I_list.append(mean_V_I)
    m_vec=np.sum(ST,axis=1)/(h*n_timesteps*0.01)
    m_E_list.append(m_vec[:N_E])
    m_I_list.append(m_vec[-N_I:])

#loads and process predictions

v_E_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_E_array.npy')
v_I_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_I_array.npy')
q_E_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\q_E_array.npy')
q_I_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\q_I_array.npy')

v_E_array=v_E_array[[0,3,6,9,12]]
v_I_array=v_I_array[[0,3,6,9,12]]

sigma_E_array=q_E_array[[0,3,6,9,12]]
sigma_I_array=q_I_array[[0,3,6,9,12]]

J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
J_inv=np.linalg.inv(J_block)
deltam_E=(1/np.sqrt(K))*(J_inv[0,0]*v_E_array+J_inv[0,1]*v_I_array)
deltam_I=(1/np.sqrt(K))*(J_inv[1,0]*v_E_array+J_inv[1,1]*v_I_array)
m_E_array=100*(0.1*np.ones(5)+deltam_E)
m_I_array=100*(0.2*np.ones(5)+deltam_I)

sigma_E_array=np.sqrt(10000*q_E_array[[0,3,6,9,12]]-m_E_array**2)
sigma_I_array=np.sqrt(10000*q_I_array[[0,3,6,9,12]]-m_I_array**2)

#plots the figure for E population

fig_E= plt.figure(figsize=(15, 8))
gs = gridspec.GridSpec(2, 2, width_ratios=[2, 3])  # 2 rows, 2 columns
ax1 = fig_E.add_subplot(gs[0, 0])
ax2 = fig_E.add_subplot(gs[1, 0])
ax3 = fig_E.add_subplot(gs[:, 1])
#axins = inset_axes(ax3, width="30%", height="30%", loc='center')  # Inset size and location
ax2.plot(np.arange(5),np.mean(np.array(m_E_list),axis=1),c='brown',label='firing rate mean',linewidth=5,zorder=2)
ax2.plot(np.arange(5),np.std(np.array(m_E_list),axis=1),c='green',label='firing rate standard deviation',linewidth=5,zorder=2)
ax1.plot(np.arange(5),np.mean(np.array(mean_V_E_list),axis=1),c='orange',label='average synaptic currents',linewidth=5,zorder=2)
ax1.plot(np.arange(5),v_E_array,marker='*',color='purple',linewidth=3,markersize=15,markeredgewidth=3,zorder=4,label='theory')
ax2.plot(np.arange(5),m_E_array,marker='*',color='purple',linewidth=3,markersize=15,markeredgewidth=3,zorder=4,label='theory')
ax2.plot(np.arange(5),sigma_E_array,marker='*',color='purple',linewidth=3,markersize=15,markeredgewidth=3,zorder=4)
for xd in range(5):
    ax1.scatter([xd],[np.mean(np.array(mean_V_E_list),axis=1)[xd]],c=colormap_list[xd],marker='s',s=230,zorder=3)
    ax2.scatter([xd,xd],[np.mean(np.array(m_E_list),axis=1)[xd],np.std(np.array(m_E_list),axis=1)[xd]],c=colormap_list[xd],marker='s',s=230,zorder=3)
    sns.kdeplot(m_E_list[xd],clip=(0,39),color=colormap_list[xd], ax=ax3,label=f'{xd} u',linewidth=5.3,zorder=1)
    ax3.plot([np.mean(np.array(m_E_list),axis=1)[xd],np.mean(np.array(m_E_list),axis=1)[xd]+0.01],[0,0.139],color=colormap_list[xd],linewidth=3.6)
    #axins.plot([np.mean(np.array(m_E_list),axis=1)[xd],np.mean(np.array(m_E_list),axis=1)[xd]+0.001],[0.3,0.5],color=colormap_list[xd],linewidth=5)
ax3.set_xlabel('firing rate',fontsize=16)
ax2.set_xlabel('external input strength',fontsize=16)
ax1.set_xlabel('')
ax2.set_ylabel('firing rate',fontsize=16)
ax1.set_ylabel('average population potential',fontsize=16)
ax2.set_xticks([0,1,2,3,4])
ax3.set_ylabel('probability densiity',fontsize=16)
#axins.plot([0.8,0.89],[0.3,0.4],c='white')
#axins.plot([1.4,1.5],[0.3,0.4],c='white')
#axins.set_title('mean firing rates')
#axins.set_xticks([])
#axins.set_yticks([])
ax3.set_ylim(0,0.139)
ax1.legend(fontsize=16)
ax2.legend(fontsize=13)
ax3.legend(title='latent modulus',fontsize=20,title_fontsize=20)
plt.tight_layout()
#plt.subplots_adjust(top=0.93) 
#plt.suptitle('E population',fontsize=23)
fig_E.savefig(r'C:\Users\Usuario\Desktop\python\figures_amitges\fig_2_fig_E.png')
plt.show()

#plots the figure for I population

fig_I= plt.figure(figsize=(15, 8))
gs = gridspec.GridSpec(2, 2, width_ratios=[2, 3])  # 2 rows, 2 columns
ax1 = fig_I.add_subplot(gs[0, 0])
ax2 = fig_I.add_subplot(gs[1, 0])
ax3 = fig_I.add_subplot(gs[:, 1])
axins = inset_axes(ax3, width="30%", height="30%", loc='center')  # Inset size and location
ax2.plot(np.arange(5),np.mean(np.array(m_I_list),axis=1),c='brown',label='firing rate mean',linewidth=5,zorder=2)
ax2.plot(np.arange(5),np.std(np.array(m_I_list),axis=1),c='green',label='firing rate standard deviation',linewidth=5,zorder=2)
ax1.plot(np.arange(5),np.mean(np.array(mean_V_I_list),axis=1),c='orange',label='average synaptic currents',linewidth=5,zorder=2)
ax1.plot(np.arange(5),v_I_array,marker='*',color='purple',linewidth=3,markersize=15,markeredgewidth=3,zorder=4,label='theory')
ax2.plot(np.arange(5),m_I_array,marker='*',color='purple',linewidth=3,markersize=15,markeredgewidth=3,zorder=4,label='theory')
ax2.plot(np.arange(5),sigma_I_array,marker='*',color='purple',linewidth=3,markersize=15,markeredgewidth=3,zorder=4)
for xd in range(5):
    ax1.scatter([xd],[np.mean(np.array(mean_V_I_list),axis=1)[xd]],c=colormap_list[xd],marker='s',s=230,zorder=3)
    ax2.scatter([xd,xd],[np.mean(np.array(m_I_list),axis=1)[xd],np.std(np.array(m_I_list),axis=1)[xd]],c=colormap_list[xd],marker='s',s=230,zorder=3)
    sns.kdeplot(m_I_list[xd],clip=(0,103),color=colormap_list[xd], ax=ax3,label=f'{xd} u',linewidth=5.3,zorder=1)
    ax3.plot([np.mean(np.array(m_I_list),axis=1)[xd],np.mean(np.array(m_I_list),axis=1)[xd]+0.01],[0,0.046],color=colormap_list[xd],linewidth=2.8)
    axins.plot([np.mean(np.array(m_I_list),axis=1)[xd],np.mean(np.array(m_I_list),axis=1)[xd]+0.001],[0.3,0.5],color=colormap_list[xd],linewidth=5)
ax3.set_xlabel('firing rate',fontsize=16)
ax2.set_xlabel('external input strength',fontsize=16)
ax1.set_xlabel('')
ax2.set_ylabel('firing rate',fontsize=16)
ax1.set_ylabel('average population potential',fontsize=16)
ax2.set_xticks([0,1,2,3,4])
ax3.set_ylabel('probability densiity',fontsize=16)
#axins.plot([0.8,0.89],[0.3,0.4],c='white')
#axins.plot([1.4,1.5],[0.3,0.4],c='white')
axins.set_title('mean firing rates')
#axins.set_xticks([])
axins.set_yticks([])
ax3.set_ylim(0,0.046)
ax1.legend(fontsize=16)
ax2.legend(fontsize=13)
ax3.legend(title='latent modulus',fontsize=20,title_fontsize=20)
plt.tight_layout()
#plt.subplots_adjust(top=0.93) 
#plt.suptitle('I population',fontsize=23)
fig_I.savefig(r'C:\Users\Usuario\Desktop\python\figures_amitges\fig_2_fig_I.png')
plt.show()

#We join the previous figures

fig_E = mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\fig_2_fig_E.png')
fig_I= mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\fig_2_fig_I.png')

fig, axes = plt.subplots(2,1, figsize=(13, 13)) 

axes[0].imshow(fig_E)
axes[0].axis('off')
axes[0].set_title('E population',fontsize=23)
axes[1].imshow(fig_I)
axes[1].axis('off')
axes[1].set_title('I population',fontsize=23)
plt.tight_layout()
plt.show()