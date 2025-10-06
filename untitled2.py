import numpy as np
import matplotlib.pyplot as plt


N=10


def f(x):
    return -3-x**2

yellow_shades = [
    '#b58900',
    '#c89c00',
    '#d9ae00',
    '#eac100',
    '#fbd300',
    '#ffdc00',
    '#ffe200',
    '#ffee00',
    '#fff500',
    '#ffff00'
]
surviving_neurons=[0,1,2,3,4,5,6,7,8,9]
F=[(-N/6)*(f(-3+6*(n+1)/N)-f(-3+6*n/N)) for n in range(N)]
T=[f(-3+6*(n+1)/N)+F[n]*(-3+6*(n+1)/N) for n in range(N)]
E=np.ones(N)
D=-1*np.ones(N)
for n in range(N):
    if n not in surviving_neurons:
        F[n]=0
        D[n]=0
        E[n]=0
    

J=np.zeros((N,N))
for i in range(N):
     J[:,i]=E*D[i]


x_values=np.linspace(-3,3,1000)
for n in surviving_neurons:
    plt.plot(x_values,T[n]-F[n]*x_values,color=yellow_shades[n])
   
plt.plot(x_values,f(x_values),c='blue')
plt.xlabel('external input')   
plt.ylabel('latent variable') 
plt.title('noise')
plt.show()

x_values=np.linspace(-3,3,1000)
for n in surviving_neurons:
    plt.plot(x_values,T[n]-F[n]*x_values,color=yellow_shades[n])
   
plt.plot(x_values,f(x_values),c='blue')

V0=np.zeros(N)
t_max=10
dt=0.1/N**2
c=np.linspace(-3,3,int(t_max/dt))+6/t_max*np.ones(int(t_max/dt))

ST_array=[]
ST_array.append(np.zeros(N))
y_array=[]
y_array.append(f(-3)-1)
V_array=[]
V0=-3*np.array(F)+(f(-3)-1)*np.array(E)
V_array.append(V0)
ETA=np.random.normal(0,3.2,(N,int(t_max/dt)))
for i in range(int(t_max/dt)-1):
    V=V_array[i]+dt*(-np.array(V_array[i])+np.array(F)*c[i])+np.dot(J,ST_array[i])+np.sqrt(dt)*ETA[:,i]
    ST=(T<=V).astype(int)
    y=y_array[i]-dt*y_array[i]+np.dot(D,ST_array[i])
    V_array.append(V)
    ST_array.append(ST)
    y_array.append(y)
    
plt.plot(np.linspace(-3,3,int(t_max/dt)),y_array)
plt.xlabel('external input')   
plt.ylabel('latent variable')   
plt.title('noise')
plt.show()

for i in surviving_neurons:
    spike_times=np.where(np.array(ST_array)[:,i]==1)[0]
    plt.scatter(spike_times,i*np.ones(len(spike_times)),color=yellow_shades[i])
plt.xlabel('time')
plt.ylabel('neuron index')
plt.title('noise')
plt.show()

plt.plot(np.linspace(-3,3,int(t_max/dt)),y_array,c='#4682B4',label='output')
plt.title('noise')
plt.plot(x_values,f(x_values),c='blue',label='goal')

plt.xlabel('external input')   
plt.ylabel('latent variable') 
plt.legend()
plt.title('noise')
plt.show()



V_array=np.array(V_array)+(10)*np.array(ST_array)
np.linspace(-3,3,int(t_max/dt))
plt.plot(np.linspace(-3,3,int(t_max/dt)),V_array[:,3])
plt.plot(np.linspace(-3,3,int(t_max/dt)),V_array[:,6])
plt.title('noise')
plt.show()



for i in surviving_neurons:
    plt.plot(np.linspace(-3,3,int(t_max/dt)),V_array[:,i],color=yellow_shades[i])
plt.plot(np.linspace(-3,3,int(t_max/dt)),V_array[:,5],color=yellow_shades[5],label='neuron indices')
    
plt.xlabel('time')
plt.ylabel('membrane potential')
plt.legend()
plt.title('noise')
plt.show()
    

print(ST)
    