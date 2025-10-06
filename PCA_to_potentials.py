import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from mpl_toolkits.mplot3d import Axes3D 
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec

# Define the basic parameters of the network
K=1633
N_I = 5300
N_E =5300
N_X=5300

n_timesteps = 3888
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




t_bound=0.01*h*n_timesteps
time_array=np.linspace(0,t_bound,n_timesteps)
input_1=1*(1.8*np.cos(8*time_array-0.8)+np.sin(8*time_array-0.8))
input_2=1*(1.8*np.cos(8*time_array-0.8)-np.sin(8*time_array-0.8))

V_arrays=[]
for xd in range(1):
    ST = np.zeros((N_I+N_E, n_timesteps))
    V_0 = np.random.normal(0, 10, N_I+N_E)+resting_potentials # Initial conditions
    V_0=V_0+3*b_ext_1+3*b_ext_2
    V_array = np.zeros((N_I+N_E, n_timesteps))
    V_array[:, 0] = V_0
    V_array_passive = np.zeros((N_I+N_E, n_timesteps))
    V_array_passive[:,0]=V_0
    for i in tqdm(np.arange(1, n_timesteps)):
         V_array[:, i] = V_array[:, i-1] +(1/tau)*((-lamb*V_array[:, i-1]+resting_potentials+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
         ST[:, i] = (threshold < V_array[:, i]).astype(int)
         V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(new_matrix,ST[:, i-1]))

    time_window=2.3
    V_windowed=np.array([np.average(V_array_passive[:N_E,i:i+int(time_window/h)],axis=1)for i in np.arange(int(time_window/h),n_timesteps)]).T
    V_arrays.append(V_windowed)


n_timesteps = -int(time_window/h)+n_timesteps
V_array=np.zeros((N_E,n_timesteps))
for i in range(1):
    V_array=V_array+V_arrays[i]/1

#We implement PCA

V_centered = V_array - np.mean(V_array, axis=1, keepdims=True)
cov_matrix = np.cov(V_centered, rowvar=True)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)


indices=np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[indices]
eigenvectors = eigenvectors[:,indices]
pca1=np.dot(eigenvectors[:,0],V_centered)
pca2=np.dot(eigenvectors[:,1],V_centered)
pca3=np.dot(eigenvectors[:,2],V_centered)
pca4=np.dot(eigenvectors[:,3],V_centered)
pca5=np.dot(eigenvectors[:,4],V_centered)

print(pca1.shape)
uniform=np.ones(len(eigenvectors[0]))/np.sqrt(len(eigenvectors[0]))
nonuniform=(b_ext_1+b_ext_2)[:N_E]/np.sqrt(len(eigenvectors[0]))

v_E=np.dot(uniform,V_centered)
pc1pred=np.dot(nonuniform,V_centered)

#plots the results
time_array=np.linspace(0,n_timesteps*h*0.01,n_timesteps)
plt.plot(time_array,pca1,color='red')
plt.show()
plt.plot(time_array,pca2)
plt.show()
plt.plot(time_array,pca3)
plt.show()
plt.plot(time_array,pca4)
plt.show()
plt.plot(time_array,pca5)
plt.show()
plt.plot(time_array,v_E)
plt.show()
plt.plot(time_array,pc1pred)
plt.show()

explained_variance=(100/np.sum(eigenvalues[:5]))*eigenvalues[:5]
plt.bar(np.arange(1,6),explained_variance)
plt.show()

plt.plot(time_array,(pca1+2700)/12000,color='pink')
plt.plot(time_array,(pca2)/12000,color='pink')
plt.plot(time_array,(pca3-1800)/12000,color='pink')

ax = plt.gca()  # get current axes
ax.set_aspect('equal', adjustable='box')

plt.show()

fig,axes=plt.subplots(figsize=(8, 8))

gs = gridspec.GridSpec(2, 1, height_ratios=[2,1])

ax0 = fig.add_subplot(gs[0])

ax1 = fig.add_subplot(gs[1])
                       
ax0.plot(time_array,(0.8*pca1+2700)/12000,color='pink')
ax0.plot(time_array,(-0.8*pca2)/12000,color='pink')
ax0.plot(time_array,(-1.3*pca3-1800)/12000,color='pink')

ax0.set_aspect('equal', adjustable='box')

raster=mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\Rasters_ultimafigura.png')

ax1.imshow(raster, aspect='auto')
ax1.axis('off')
ax0.axis('off')
fig.axis('off')
plt.tight_layout()
plt.show()



#figura vertical

fig,axes=plt.subplots(figsize=(8, 8))
ax0 = fig.add_axes([0, 0.505, 1, 0.6])
ax1 = fig.add_axes([0, 0.01, 1, 0.65])
ax0.plot(time_array,(0.8*pca1+2700)/23800,color='mediumorchid',linewidth=8)
ax0.plot(time_array,(-0.8*pca2)/23800,color='mediumorchid',linewidth=8)
ax0.plot(time_array,(-1.3*pca3-2383)/23800,color='mediumorchid',linewidth=8)
ax0.plot([0.455,0.455],[-0.153,0.23],color='black',linewidth=1)
ax0.plot([0.855,0.855],[-0.153,0.23],color='black',linewidth=1)
ax0.plot([1.255,1.255],[-0.153,0.23],color='black',linewidth=1)
ax0.plot([0.058,0.058],[-0.153,0.23],color='black',linewidth=1)

ax0.set_aspect('equal', adjustable='box')

raster=mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\Rasters_ultimafigura.png')

ax1.imshow(raster, aspect='auto')
ax1.axis('off')
ax0.axis('off')
axes.axis('off')
plt.tight_layout()
plt.savefig(r'C:\Users\Usuario\Desktop\python\figures_amitges\ultimafigura_mig.png')


plt.show()

###



#plot ultima figura


fig,axes=plt.subplots(figsize=(8,5))
ax0 = fig.add_axes([0, -0.03, 0.53, 1])
ax1 = fig.add_axes([0.5, 0.0, 0.5, 1])

esquerra=mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\ultimafigura_esquerra.png')
mig=mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\ultimafigura_mig.png')
ax0.imshow(esquerra)
ax1.imshow(mig)
for ax in [ax0, ax1]:
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
ax0.set_xlabel('0°                                         360°',fontsize=16,labelpad=5)
ax1.set_xlabel(' 0°                                       360°',fontsize=16,labelpad=5)

ax0.set_ylabel('             Neurons                 Latents     ',fontsize=16,labelpad=5)
ax0.set_title('V1 recordings',fontsize=16,y=1.05)
ax1.set_title('Simulation',fontsize=16,y=0.95)

plt.tight_layout()
axes.axis('off')
plt.savefig(r'C:\Users\Usuario\Desktop\python\figures_amitges\ultimafigura_dalt.png')
plt.show()



###

print(np.var(pca1),np.var(v_E),np.dot(uniform,uniform))

overlap_matrix = np.array([
    [
        np.dot(eigenvectors[0], b_ext_1[:N_E] / np.sqrt(N_E)),
        np.dot(eigenvectors[0], b_ext_2[:N_E] / np.sqrt(N_E)),
        np.dot(eigenvectors[0], uniform)
    ],
    [
        np.dot(eigenvectors[1], b_ext_1[:N_E] / np.sqrt(N_E)),
        np.dot(eigenvectors[1], b_ext_2[:N_E] / np.sqrt(N_E)),
        np.dot(eigenvectors[1], uniform)
    ],
    [
        np.dot(eigenvectors[2], b_ext_1[:N_E] / np.sqrt(N_E)),
        np.dot(eigenvectors[2], b_ext_2[:N_E] / np.sqrt(N_E)),
        np.dot(eigenvectors[2], uniform)
    ]
])

plt.imshow(overlap_matrix,cmap='gray')
plt.show()





from scipy.interpolate import interp1d

v_E_array=np.load(r'C:\Users\Usuario\Desktop\python\arrays\v_E_array.npy')
v_E=interp1d(np.linspace(0,5,15), 0.3*v_E_array, kind='linear', fill_value='extrapolate')

x = np.linspace(-5, 5, 50)
y = np.linspace(-5, 5, 50)
X, Y = np.meshgrid(x, y)
Z =  v_E(np.sqrt(X**2+Y**2)) 

# --- Curve data (helix) ---
t = np.linspace(0, 10, 200)
x_curve = input_1
y_curve = input_2
z_curve = v_E(np.sqrt(input_1**2+input_2**2))+0.1

# --- Plotting ---
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Plot surface
surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, edgecolor='none')

# Plot curve
ax.plot(x_curve, y_curve, z_curve, color='red', linewidth=2, label='Curve',alpha=1)
ax.view_init(elev=30, azim=60)
plt.show()

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from plotly.colors import sample_colorscale


# Original values (full scale)
val = np.linspace(0, 0.99, 15)

# Sample Viridis_r colors
colors = sample_colorscale('Viridis',val)


pio.renderers.default = 'browser'

# Surface
x = np.linspace(-2.3, 2.3, 50)
y = np.linspace(-2.3, 2.3, 50)
X, Y = np.meshgrid(x, y)
Z = v_E(np.sqrt(X**2 + Y**2))

# Curve
t = np.linspace(0, 10, 200)
x_curve = input_1
y_curve = input_2
z_curve = v_E(np.sqrt(input_1**2 + input_2**2)) + 0.01

# Create figure
fig = go.Figure()

# Surface
fig.add_trace(go.Surface(z=Z, x=X, y=Y, opacity=0.8, colorscale='Viridis_r', showscale=False)) #colorscale='Viridis_r', opacity=0.8, showscale=False))

for i in range(15):
    x_curvexd=0.18*i*np.cos(np.linspace(0,7,30))
    y_curvexd=0.18*i*np.sin(np.linspace(0,7,30))
    z_curvexd=v_E(0.18*i)*np.ones(30)
    fig.add_trace(go.Scatter3d(
        x=x_curvexd, y=y_curvexd, z=z_curvexd,
        mode='lines',
        line=dict(color=colors[i], width=3)
    ))
# Curve on top
fig.add_trace(go.Scatter3d(
    x=x_curve, y=y_curve, z=z_curve,
    mode='lines',
    line=dict(color='purple', width=12),
    name='Curve'
))

fig.update_layout(
    scene=dict(
        xaxis=dict(title='First latent variable', tickvals=[0],  showticklabels=False),
        yaxis=dict(title='Second latent variable', tickvals=[0],  showticklabels=False),
        zaxis=dict(title='Mean population potential', tickvals=[0],  showticklabels=False)
    )
)

fig.update_layout(
    scene=dict(
        xaxis=dict(
            title=dict(text='First latent variable', font=dict(size=16)),
            tickvals=[0],
            showticklabels=False
        ),
        yaxis=dict(
            title=dict(text='Second latent variable', font=dict(size=16)),
            tickvals=[0],
            showticklabels=False
        ),
        zaxis=dict(
            title=dict(text='Mean population potential', font=dict(size=16)),
            tickvals=[0],
            showticklabels=False
        )
    )
)


# Show figure
fig.show()



##### Figura definitiva


from matplotlib.patches import Patch

fig,axes=plt.subplots(figsize=(10,10))
ax0 = fig.add_axes([0, 0.5, 1, 0.5])
ax1 = fig.add_axes([0, 0.0, 1, 0.5])
legend_elements = [
    Patch(facecolor='purple', edgecolor='purple', label='Stimulus representation'),
    
]
ax1.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.1, 0.9),fontsize=14)

dalt=mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\ultimafigura_dalt.png')
baix=mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\ultimafigura_baix.png')
ax0.imshow(dalt)
ax1.imshow(baix)

for ax in [ax0, ax1]:
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
ax0.set_xlabel('',fontsize=16,labelpad=5)
ax1.set_xlabel('',fontsize=16,labelpad=5)

ax0.set_ylabel('             Neurons                 Latents     ',fontsize=16,labelpad=5)
ax0.set_title('',fontsize=16,y=1.05)
ax1.set_title('Latent manifold projection',fontsize=16,y=0.97)

plt.tight_layout()
axes.axis('off')

plt.show()


