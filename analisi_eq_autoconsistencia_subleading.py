# -*- coding: utf-8 -*-
"""
Created on Fri Sep 26 22:10:44 2025

@author: Usuario
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import scipy.integrate as integrate
from scipy.special import erf
from scipy.interpolate import interp1d

K=333
tau=1.5
lamb=1

xd=np.sqrt(tau)*3.3
J_IX = 2.4*xd
J_EX = 1.5*xd
J_EE = 3*xd
J_EI = -9*xd
J_IE = 6*xd
J_II = -15*xd

threshold =28
V_reset = -3

std_b_ext = 8.38

J_block=np.array([[J_EE,J_EI],[J_IE,J_II]])
externals=np.array([J_EX,J_IX])
J_inv=np.linalg.inv(J_block)
m_E,m_I=-np.dot(J_inv,externals)
print(m_E,m_I)
print(J_inv)
sigma_E=np.sqrt(J_EE**2*m_E+J_EI**2*m_I)
sigma_I=np.sqrt(J_IE**2*m_E+J_II**2*m_I)


def phi_Ereal(mu):
    f=lambda t:np.exp(t**2)*(1+erf(t))
    result,_=integrate.quad(f,np.sqrt(lamb*tau)*(V_reset-mu)/(sigma_E),np.sqrt(lamb*tau)*(threshold-mu)/(sigma_E))
    return lamb/(tau*np.sqrt(3.141592)*result)
phi_Ereal=np.vectorize(phi_Ereal)

mu_array=np.linspace(-50,80,500)
plt.plot(mu_array,phi_Ereal(mu_array))
phi_E_array=phi_Ereal(np.linspace(-50,50,200))
#pendent_E=phi_Ereal(20)-phi_Ereal(19)
#valor_E=phi_Ereal(19)
#k_E=valor_E/np.exp(19*pendent_E/valor_E)
#c_E=pendent_E/valor_E

print(phi_E_array)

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
print(phi_E(55.334))
print(np.arange(1,200))

print(sigma_E,sigma_I)
phi_E=np.vectorize(phi_E, otypes=[float]) 

print(phi_E(np.array([55.334,55]))) 
plt.plot(mu_array,phi_E(mu_array))
plt.show()      
            
print(phi_E(mu_array))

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

plt.plot(mu_array,phi_Ireal(mu_array))
plt.plot(mu_array,phi_I(mu_array))
plt.show()  



#def Phi(v_E,v_I,q_E,q_I,I):
#    return [
#    k_E*safe_exp(2*c_E*(v_E + c_E*(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + J_EX**2))),
#    k_I*safe_exp(2*c_I*(v_I + c_I*(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + J_IX**2)))]
def deltam_E_func(I):
    return 0
def deltam_I_func(I):
    return 0
for xd in range(2):
    def Phi_E(v_E,q_E,q_I,I):
        f_E=lambda x: phi_E(lamb*v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + 0*J_EX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        result_E,_=integrate.fixed_quad(f_E,-7,+7,n=70)
        return result_E-m_E-0.183*deltam_E_func(I)
    Phi_E=np.vectorize(Phi_E)

    def Phi_I(v_I,q_E,q_I,I):
        f_I=lambda x: phi_I(lamb*v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + 0*J_IX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        result_I,_=integrate.fixed_quad(f_I,-7,+7,n=70)
        return result_I-m_I-0.183*deltam_I_func(I)
    Phi_I=np.vectorize(Phi_I)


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
        f=lambda x: lamb*phi_E_derivative(lamb*v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + 0*J_EX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-x**2/2)
        result,_=integrate.fixed_quad(f,-7,+7,n=70)
        return result
    Phi_E_vderivative=np.vectorize(Phi_E_vderivative)

    def Phi_I_vderivative(v_I,q_E,q_I,I):
        f=lambda x: lamb*phi_I_derivative(lamb*v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + 0*J_IX**2)*x)*(1/(np.sqrt(2*3.141592)))*np.exp(-x**2/2)
        result,_=integrate.fixed_quad(f,-7,+7,n=70)
        return result
    Phi_I_vderivative=np.vectorize(Phi_I_vderivative)    


    def Phi(v_E,v_I,q_E,q_I,I):
        f_E=lambda x: phi_E(lamb*v_E+np.sqrt(std_b_ext**2*I**2 + J_EE**2*q_E + J_EI**2*q_I + 0*J_EX**2)*x)**2*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        f_I=lambda x: phi_I(lamb*v_I+np.sqrt(std_b_ext**2*I**2 + J_IE**2*q_E + J_II**2*q_I + 0*J_IX**2)*x)**2*(1/(np.sqrt(2*3.141592)))*np.exp(-(x**2)/2)
        result_E,_=integrate.fixed_quad(f_E,-7,+7,n=70)
        result_I,_=integrate.fixed_quad(f_I,-7,+7,n=70)
        return [result_E,result_I]
    Phi=np.vectorize(Phi)


###


    v_E=v_I=10
    q_E,q_I=1*m_E**2,1*m_I**2



    q_E_array=[]
    q_I_array=[]
    v_E_array=[]
    v_I_array=[]

    for I in np.linspace(0,4,15):
    #I=np.sqrt(J)
        print(I)
    
        v_E=v_I=0
        q_E,q_I=0*m_E**2,0*m_I**2
        for n in range(17):
            for m in range(17):
                v_E=v_E-Phi_E(v_E,q_E,q_I,I)/Phi_E_vderivative(v_E, q_E, q_I, I)
                v_I=v_I-Phi_I(v_I,q_E,q_I,I)/Phi_I_vderivative(v_I, q_E, q_I, I)
           
            [q_E,q_I]=Phi(v_E,v_I,q_E,q_I,I)
        print(v_E,v_I)

        q_E_array.append(q_E)
        q_I_array.append(q_I)
        v_E_array.append(v_E)
        v_I_array.append(v_I)
    v_I_array=np.array(v_I_array)
    v_E_array=np.array(v_E_array)
    q_I_array=np.array(q_I_array)
    q_E_array=np.array(q_E_array)
    
    deltam_E=(1/np.sqrt(K))*(J_inv[0,0]*(v_E_array+0*np.ones(15))+J_inv[0,1]*(v_I_array+0*np.ones(15)))
    deltam_I=(1/np.sqrt(K))*(J_inv[1,0]*(v_E_array+0*np.ones(15))+J_inv[1,1]*(v_I_array+0*np.ones(15)))

    deltam_E_func=interp1d(np.linspace(0,4,15), deltam_E,kind='linear', fill_value='extrapolate')
    deltam_I_func=interp1d(np.linspace(0,4,15), deltam_I,kind='linear', fill_value='extrapolate')
#potser cal canviar l'ordre?

plt.plot(np.linspace(0,I,15),np.array(q_E_array))
plt.show()

plt.plot(np.linspace(0,I,15),np.array(q_I_array))
plt.show()

plt.plot(np.linspace(0,I,15),np.array(v_I_array))
plt.show()

plt.plot(np.linspace(0,I,15),np.array(v_E_array))
plt.plot(np.linspace(0,I,15),np.sqrt(K)*(J_block[0,0]*deltam_E+J_block[0,1]*deltam_I))
plt.show()

plt.plot(np.linspace(0,I,15),deltam_E_func(np.linspace(0,I,15)))
plt.show()

plt.plot(np.linspace(0,I,15),deltam_I_func(np.linspace(0,I,15)))
plt.show()

plt.plot(np.linspace(0,4,15),deltam_I)
plt.show()
np.save(r'C:\Users\Usuario\Desktop\python\arrays\v_E_array.npy',np.array(v_E_array))
np.save(r'C:\Users\Usuario\Desktop\python\arrays\v_I_array.npy',np.array(v_I_array))
print(J_inv[0,0]*J_EX+J_inv[0,1]*J_IX)
print(v_E_array[0],q_E_array[0],q_I_array[0])

print(deltam_E)
print(deltam_I)