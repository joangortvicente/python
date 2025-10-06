import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy.integrate as integrate
from scipy.special import erf

tau=2.5

xd=np.sqrt(tau)*3.3
J_IX = 2.4*xd
J_EX = 1.5*xd
J_EE = 3*xd
J_EI = -9*xd
J_IE = 6*xd
J_II = -15*xd

threshold =18
V_reset = -3

std_b_ext = 8.38

J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
externals=np.array([J_EX,J_IX])
m_E,m_I=-np.dot(np.linalg.inv(J_block),externals)

sigma_E=np.sqrt(J_EE**2*m_E+J_EI**2*m_I)
sigma_I=np.sqrt(J_IE**2*m_E+J_II**2*m_I)


def phi_E(mu):
    f=lambda t:np.exp(t**2)*(1+erf(t))
    result,_=integrate.quad(f,np.sqrt(tau)*(V_reset-mu)/(sigma_E),np.sqrt(tau)*(threshold-mu)/(sigma_E))
    return 1/(tau*np.sqrt(3.141592)*result)
phi_E=np.vectorize(phi_E)

def phi_I(mu):
    f=lambda t:np.exp(t**2)*(1+erf(t))
    result,_=integrate.quad(f,np.sqrt(tau)*(V_reset-mu)/(sigma_I),np.sqrt(tau)*(threshold-mu)/(sigma_I))
    return 1/(tau*np.sqrt(3.141592)*result)
phi_I=np.vectorize(phi_I)

mu_array=np.linspace(-60,20,200)
plt.plot(mu_array,phi_E(mu_array))
plt.show()

c_E,k_E=0.11,0.1
epsilon=0.03

err_vec=[]
for n in tqdm(range (300), 'exponential fitting') :
    k_E,c_E=k_E-epsilon*np.sum((k_E*np.exp(c_E*mu_array)-phi_E(mu_array))*np.exp(c_E*mu_array))/len(mu_array),c_E-epsilon*np.sum((k_E*np.exp(c_E*mu_array)-phi_E(mu_array))*k_E*mu_array*np.exp(c_E*mu_array))/len(mu_array)
    err_vec.append(np.sum((k_E*np.exp(c_E*mu_array)-phi_E(mu_array))**2)/len(mu_array))

c_I,k_I=0.11,0.1
epsilon=0.03


for n in tqdm(range (300), 'exponential fitting') :
    k_I,c_I=k_I-epsilon*np.sum((k_I*np.exp(c_I*mu_array)-phi_I(mu_array))*np.exp(c_I*mu_array))/len(mu_array),c_I-epsilon*np.sum((k_I*np.exp(c_I*mu_array)-phi_I(mu_array))*k_I*mu_array*np.exp(c_I*mu_array))/len(mu_array)
    
plt.plot(mu_array,phi_E(mu_array))
plt.plot(mu_array,k_E*np.exp(c_E*mu_array))
plt.show()

plt.plot(mu_array,phi_I(mu_array))
plt.plot(mu_array,k_I*np.exp(c_I*mu_array))
plt.show()

plt.scatter(np.arange(300),np.array(err_vec))
plt.show()



def safe_phi_E(x):
    return phi_E(np.clip(x,-700,50))
def safe_phi_I(x):
    return phi_I(np.clip(x,-700,50))
#def Phi(v_E,v_I,q_E,q_I,I):
#    return [
#    k_E*safe_exp(2*c_E*(v_E + c_E*(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + J_EX**2))),
#    k_I*safe_exp(2*c_I*(v_I + c_I*(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + J_IX**2)))]

def Phi(v_E,v_I,q_E,q_I,I):
    f_E=lambda x: safe_phi_E(v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + J_EX**2)*x)**2*(1/(np.sqrt(2*3.141592)))*np.exp(-x**2/2)
    f_I=lambda x: safe_phi_I(v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + J_IX**2)*x)**2*(1/(np.sqrt(2*3.141592)))*np.exp(-x**2/2)
    result_E,_=integrate.fixed_quad(f_E,-7,+7,n=100)
    result_I,_=integrate.fixed_quad(f_I,-7,+7,n=100)
    return [result_E,result_I]



###


v_E=v_I=0
q_E,q_I=m_E**2,m_I**2



q_E_array=[]
q_I_array=[]
v_E_array=[]
v_I_array=[]

for I in np.linspace(0,5,30):
    for n in tqdm(range(30),f'solució numèrica I={I}'):
        v_E=(1/c_E)*np.log(m_E/k_E)-(c_E/2)*(std_b_ext**2*I**2+J_EE**2*q_E+J_EI**2*q_I+J_EX**2)
        v_I=(1/c_I)*np.log(m_I/k_I)-(c_I/2)*(std_b_ext**2*I**2+J_IE**2*q_E+J_II**2*q_I+J_IX**2)
        q_E,q_I=Phi(v_E,v_I,q_E,q_I,I)
        if n in range(5):
            print(v_E,v_I,q_E,q_I)
    q_E_array.append(q_E)
    q_I_array.append(q_I)
    v_E_array.append(v_E)
    v_I_array.append(v_I)
    

plt.plot(np.linspace(0,5,30),np.array(q_E_array))
plt.show()

plt.plot(np.linspace(0,5,30),np.array(q_I_array))
plt.show()

plt.plot(np.linspace(0,5,30),np.array(v_I_array))
plt.show()

plt.plot(np.linspace(0,5,30),np.array(v_E_array))
plt.show()


