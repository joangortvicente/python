import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy.integrate as integrate
from scipy.special import erf
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

#Tenir en compte que la frequència de les franges no és la mateixa 
#que en la resta de plots!!!

# Define the basic parameters of the network

N_I = 3300
N_E =3300
N_X=3300

n_timesteps = 13000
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


V_0 = np.random.normal(-0, 0.1, N_I+N_E)  # Initial conditions
std_b_ext = 9.38
b_ext_1=np.random.normal(0,std_b_ext,N_E+N_I)
b_ext_2=np.random.normal(0,std_b_ext,N_E+N_I)
V_0=V_0+3*b_ext_1+3*b_ext_2


def acf(x, max_lag):
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    mid = result.size // 2
    acf = (np.std(x)**2)*result[mid:mid + max_lag + 1] / result[mid]  # Normalize
    return acf

K_array=[15, 65, 230,  630]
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
        return '#FFE680'  # more saturated than #FCEDBB
    elif i==1:
        return '#FFD24D'  # more saturated than #FAE18F
    elif i==2:
        return '#FFC107'  # more saturated than #F8D563
    elif i==3:
        return '#E6AC00'  # more saturated than #F4BD0B
def legend_m(i):
        return f'K={K_array[i]}'

def legend_V(K):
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
        V_array[:, i] = V_array[:, i-1] +(1/tau)*((-V_array[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(ST[:, i-1].T,J.T))
        ST[:, i] = (threshold < V_array[:, i]).astype(int)
        V_array_passive[:, i] = V_array_passive[:, i-1] +(1/tau)*((-V_array_passive[:, i-1]+b_ext_1*input_1[i-1]+b_ext_2*input_2[i-1]+m_X)*h+np.dot(new_matrix,ST[:, i-1]))
    time_window=0.6
    mean_V=[np.average(V_array_passive[:N_E,i:i+int(time_window/h)])for i in range(n_timesteps-int(time_window/h))]
    m_array=[100*np.sum(ST[:N_E,i:i+int(time_window/h)])/(time_window*(N_E)) for i in range(n_timesteps-int(time_window/h))]
    V_autocorrelations.append(acf(mean_V,5800))
    m_autocorrelations.append(acf(m_array,5800))

#Computes the assymptotic limits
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
hmodulus=np.sqrt(input_1**2+input_2**2)
V_limit_autocorrelation=acf(v_E(hmodulus),5800)
m_limit_autocorrelation=np.zeros(5800)


#computes a function that spits the predicted standard deviations

def standard_deviations(K):
    hmodulus=np.sqrt(input_1**2+input_2**2)
    J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
    externals=np.array([J_EX,J_IX])
    J_inv=np.linalg.inv(J_block)
    m_E,m_I=-np.dot(J_inv,externals)
    
    sigma_E=np.sqrt(J_EE**2*m_E+J_EI**2*m_I)
    sigma_I=np.sqrt(J_IE**2*m_E+J_II**2*m_I)

    

    def phi_Ereal(mu):
        f=lambda t:np.exp(t**2)*(1+erf(t))
        result,_=integrate.quad(f,np.sqrt(lamb*tau)*(V_reset-mu)/(sigma_E),np.sqrt(lamb*tau)*(threshold-mu)/(sigma_E))
        return lamb/(tau*np.sqrt(3.141592)*result)
    phi_Ereal=np.vectorize(phi_Ereal)

    mu_array=np.linspace(-50,80,500)
    
    phi_E_array=phi_Ereal(np.linspace(-50,50,200))
    #pendent_E=phi_Ereal(20)-phi_Ereal(19)
    #valor_E=phi_Ereal(19)
    #k_E=valor_E/np.exp(19*pendent_E/valor_E)
    #c_E=pendent_E/valor_E

    

    def phi_E(x):
        if -50<x<=49.5:
            for i in range(200):
                if -50+0.5*i<x<=-50+0.5*(i+1):
                    return phi_E_array[i]+2*(phi_E_array[i+1]-phi_E_array[i])*(x+50-0.5*i)
        elif 49.5<x:
            i=198
            return phi_E_array[i]+2*(phi_E_array[i+1]-phi_E_array[i])*(x+50-0.5*i)
        else:
            return 0
    

    
    phi_E=np.vectorize(phi_E, otypes=[float]) 

    

                
    

    def phi_Ireal(mu):
        f=lambda t:np.exp(t**2)*(1+erf(t))
        result,_=integrate.quad(f,np.sqrt(lamb*tau)*(V_reset-mu)/(sigma_I),np.sqrt(lamb*tau)*(threshold-mu)/(sigma_I))
        return lamb/(tau*np.sqrt(3.141592)*result)
    phi_Ireal=np.vectorize(phi_Ireal)

    phi_I_array=phi_Ireal(np.linspace(-50,50,200))

    def phi_I(x):
        if -50<x<=49.5:
            for i in range(200):
                if -50+0.5*i<x<=-50+0.5*(i+1):
                    return phi_I_array[i]+2*(phi_I_array[i+1]-phi_I_array[i])*(x+50-0.5*i)
        elif 49.5<x:
            i=198
            return phi_I_array[i]+2*(phi_I_array[i+1]-phi_I_array[i])*(x+50-0.5*i)
        else:
            return 0
    phi_I=np.vectorize(phi_I, otypes=[float])

 



    #def Phi(v_E,v_I,q_E,q_I,I):
    #    return [
    #    k_E*safe_exp(2*c_E*(v_E + c_E*(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + J_EX**2))),
    #    k_I*safe_exp(2*c_I*(v_I + c_I*(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + J_IX**2)))]


    def Phi(v_E,v_I,q_E,q_I,I):

        f_E=lambda x: phi_E(lamb*v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + 1*J_EX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        result_E,_=integrate.fixed_quad(f_E,-7,+7,n=70)
        f_I=lambda x: phi_I(lamb*v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + 1*J_IX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        result_I,_=integrate.fixed_quad(f_I,-7,+7,n=70)
        return np.array([result_E-m_E-(1/np.sqrt(K))*(J_inv[0,0]*v_E+J_inv[0,1]*v_I), result_I-m_I-(1/np.sqrt(K))*(J_inv[1,0]*v_E+J_inv[1,1]*v_I)])




    def phi_E_derivative(mu):
        fxd=lambda t:np.exp(np.clip(t**2,0,15))*(1+erf(t))
        A=np.sqrt(tau)*(V_reset-mu)/(sigma_E)
        B=np.sqrt(tau)*(threshold-mu)/(sigma_E)
        result=-(1/lamb)*tau*np.sqrt(3.141592)*((phi_E(mu)**2))*(fxd(A)-fxd(B))
        return result
        

    def phi_I_derivative(mu):
        fxd=lambda t:np.exp(np.clip(t**2,0,15))*(1+erf(t))
        A=np.sqrt(tau)*(V_reset-mu)/(sigma_I)
        B=np.sqrt(tau)*(threshold-mu)/(sigma_I)
        result=-(1/lamb)*tau*np.sqrt(3.141592)*((phi_I(mu)**2))*(fxd(A)-fxd(B))
        return result #clip aqui si es carda 

    def Phi_E_vderivative(v_E,q_E,q_I,I):
        f=lambda x: lamb*phi_E_derivative(lamb*v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + 1*J_EX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-x**2/2)
        result,_=integrate.fixed_quad(f,-7,+7,n=70)
        return result
    Phi_E_vderivative=np.vectorize(Phi_E_vderivative)

    def Phi_I_vderivative(v_I,q_E,q_I,I):
        f=lambda x: lamb*phi_I_derivative(lamb*v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + 1*J_IX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-x**2/2)
        result,_=integrate.fixed_quad(f,-7,+7,n=70)
        return result
    Phi_I_vderivative=np.vectorize(Phi_I_vderivative)    

    def Phi_vderivative_inverse(v_E,v_I,q_E,q_I,I):
        M=np.array([[Phi_E_vderivative(v_E,q_E,q_I,I),0],[0,Phi_I_vderivative(v_I,q_E,q_I,I)]])+(1/np.sqrt(K))*J_inv
        return np.linalg.inv(M)


    def Phi2(v_E,v_I,q_E,q_I,I):
        f_E=lambda x: phi_E(lamb*v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + 1*J_EX**2)*x)**2*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        f_I=lambda x: phi_I(lamb*v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + 1*J_IX**2)*x)**2*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        result_E,_=integrate.fixed_quad(f_E,-7,+7,n=70)
        result_I,_=integrate.fixed_quad(f_I,-7,+7,n=70)
        return [result_E,result_I]
    Phi2=np.vectorize(Phi2)


    ###


    v_E=v_I=10
    q_E,q_I=1*m_E**2,1*m_I**2


    v_E_arrayxd=[]
    v_I_arrayxd=[]

    for I in np.linspace(0,5,15):
        #I=np.sqrt(J)
        
        
        v_E=v_I=0
        q_E,q_I=0*m_E**2,0*m_I**2
        for n in range(17):
            for m in range(17):
                
                [v_E,v_I]=np.array([v_E,v_I])-np.dot(Phi_vderivative_inverse(v_E, v_I, q_E, q_I, I),Phi(v_E, v_I, q_E, q_I, I))

            [q_E,q_I]=Phi2(v_E,v_I,q_E,q_I,I)
        print(v_E,v_I)

    
        v_E_arrayxd.append(v_E)
        v_I_arrayxd.append(v_I)

    v_I_arrayxd=np.array(v_I_arrayxd)
    v_E_arrayxd=np.array(v_E_arrayxd)

    
    v_Exd_values = np.linspace(0, 5, len(v_E_arrayxd))
    v_Exd = lambda x: np.interp(x, v_Exd_values, v_E_arrayxd)
    
    J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
    J_inv=np.linalg.inv(J_block)
    deltam_Exd=(1/np.sqrt(K))*(J_inv[0,0]*v_E_arrayxd+J_inv[0,1]*v_I_arrayxd)
    
    m_Exd_values = np.linspace(0, 5, len(deltam_Exd))
    m_Exd = lambda x: 0.1 + np.interp(x, m_Exd_values, deltam_Exd)
    
    print(v_Exd(hmodulus))
    std_v_E=np.std(v_Exd(hmodulus))
    std_m_E=np.std(m_Exd(hmodulus))
    return [std_v_E,std_m_E]



#Plots the autocorrelations for E population

K_values = 30*np.array([3,10,20,50,80,130,200,250,300,3050,6080,9080,13000])

results_teoria = np.array([standard_deviations(K) for K in K_values])

stds_vs=np.array([np.sqrt(V_autocorrelations[i][18]) for i in range(4)])
stds_ms=np.array([np.sqrt(m_autocorrelations[i][18]) for i in range(4)])

fig, axes = plt.subplots(2, 2, figsize=(20, 10))

for i in range(4):
    axes[0,0].plot(np.linspace(0,0.1*h*2900,2900),V_autocorrelations[i][:int(0.5*5800)],c=color_V(i), label=legend_V(i),linewidth=3)

    axes[0,1].plot(np.linspace(0,0.1*h*2900,2900),m_autocorrelations[i][:int(0.5*5800)],c=color_m(i), label=legend_m(i),linewidth=3)

    #axes[0].plot(2*np.arange(12),V_autocorrelations[i][500*np.arange(12)], marker='s', linestyle='',c=color_V(i))
    #axes[1].plot(2*np.arange(12),m_autocorrelations[i][500*np.arange(12)],marker='s', linestyle='',c=color_m(i))
axes[0,0].plot(np.linspace(0,0.1*h*2900,2900),V_limit_autocorrelation[:int(0.5*5800)],'--',c='black', label=r'K=$\infty$')
axes[0,1].plot(np.linspace(0,0.1*h*2900,2900),m_limit_autocorrelation[:int(0.5*5800)],'--',c='black', label=r'K=$\infty$')


stds_vs_teoria = results_teoria[:,0]
stds_ms_teoria = results_teoria[:,1]


axes[1,0].plot(K_array,stds_vs,color=color_V(3),linewidth=5, label='empiric')
axes[1,0].plot(K_values,stds_vs_teoria,marker='*',color='purple',linewidth=3, label='theory')
axes[1,1].plot(K_array,stds_ms,color=color_m(3),linewidth=5, label='empiric')
axes[1,1].plot(K_values,100*stds_ms_teoria,marker='*',color='purple',linewidth=3,label='theory')
#axes[1,0].set_xscale('log')
#axes[1,1].set_xscale('log')

axes[0,0].set_xlabel('time lag',fontsize=16)
axes[0,0].set_ylabel('time-lagged autocorrelation',fontsize=16)
axes[0,0].legend(fontsize=16)
axes[0,0].set_title('Mean Synaptic Currents ',fontsize=20)

axes[0,1].set_xlabel('time lag',fontsize=16)
axes[0,1].set_ylabel('time-lagged autocorrelation',fontsize=16)
axes[0,1].legend(fontsize=16)
axes[0,1].set_title('Population Rates',fontsize=20)
  
axes[1,0].set_xlabel('K',fontsize=16)
axes[1,0].set_ylabel('standard deviation',fontsize=16)
axes[1,0].legend(fontsize=16)


axes[1,1].set_xlabel('K',fontsize=16)
axes[1,1].set_ylabel('standard deviation',fontsize=16)
axes[1,1].legend(fontsize=16)
 

plt.show()


#figura amb insets



fig, axes = plt.subplots(2, 2, figsize=(20, 10))
axins_V = inset_axes(axes[1,0], width="39%", height="39%", loc='center right')
axins_m = inset_axes(axes[1,1], width="39%", height="39%", loc='center right')

for i in range(4):
    axes[0,0].plot(np.linspace(0,0.1*h*2900,2900),V_autocorrelations[i][:int(0.5*5800)],c=color_V(i), label=legend_V(i),linewidth=3)

    axes[0,1].plot(np.linspace(0,0.1*h*2900,2900),m_autocorrelations[i][:int(0.5*5800)],c=color_m(i), label=legend_m(i),linewidth=3)

    #axes[0].plot(2*np.arange(12),V_autocorrelations[i][500*np.arange(12)], marker='s', linestyle='',c=color_V(i))
    #axes[1].plot(2*np.arange(12),m_autocorrelations[i][500*np.arange(12)],marker='s', linestyle='',c=color_m(i))
axes[0,0].plot(np.linspace(0,0.1*h*2900,2900),V_limit_autocorrelation[:int(0.5*5800)],'--',c='black', label=r'K=$\infty$')
axes[0,1].plot(np.linspace(0,0.1*h*2900,2900),m_limit_autocorrelation[:int(0.5*5800)],'--',c='black', label=r'K=$\infty$')


stds_vs_teoria = results_teoria[:,0]
stds_ms_teoria = results_teoria[:,1]


axes[1,0].plot(K_array,stds_vs,color=color_V(3),linewidth=5, label='Empiric')
axes[1,0].plot(K_values,stds_vs_teoria,marker='*',color='purple',linewidth=3, label='Theory')
axes[1,1].plot(K_array,stds_ms,color=color_m(3),linewidth=5, label='Empiric')
axes[1,1].plot(K_values,100*stds_ms_teoria,marker='*',color='purple',linewidth=3,label='Theory')



axins_V.plot(K_array,stds_vs,color=color_V(3),linewidth=5)
axins_V.plot(K_values,stds_vs_teoria,marker='*',color='purple',linewidth=3)
#axins_V.plot(K_values,K_values**(1/4),'--',color='black')
axins_V.set_xscale('log')
axins_V.set_yscale('log')

#axins_m.plot(K_array,stds_ms,color=color_m(3),linewidth=5)
axins_m.plot(K_values,stds_ms_teoria,marker='*',color='purple',linewidth=3)
axins_m.plot(K_values,K_values**(-1/2),'--',color='black')
axins_m.set_xscale('log')
axins_m.set_yscale('log')

#axes[1,0].set_xscale('log')
#axes[1,1].set_xscale('log')

axes[0,0].set_xlabel('Time lag',fontsize=16)
axes[0,0].set_ylabel('Time-lagged autocorrelation',fontsize=16)
axes[0,0].legend(fontsize=16)
axes[0,0].set_title('Mean synaptic currents ',fontsize=20)

axes[0,1].set_xlabel('Time lag',fontsize=16)
axes[0,1].set_ylabel('Time-lagged autocorrelation',fontsize=16)
axes[0,1].legend(fontsize=16)
axes[0,1].set_title('Population rates',fontsize=20)
  
axes[1,0].set_xlabel('K',fontsize=16)
axes[1,0].set_ylabel('Standard deviation',fontsize=16)
axes[1,0].legend(fontsize=16)


axes[1,1].set_xlabel('K',fontsize=16)
axes[1,1].set_ylabel('Standard deviation',fontsize=16)
axes[1,1].legend(fontsize=16)

axins_V.set_title('Log scale')
axins_m.set_title('Log scale')
axins_V.set_xticks([])
axins_m.set_xticks([])
axins_V.set_yticks([])
axins_m.set_yticks([])
plt.show()


