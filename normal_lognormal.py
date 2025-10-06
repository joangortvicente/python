import numpy as np
import matplotlib.pyplot as plt


x_array=np.linspace(-3,3,300)
y_array=np.linspace(0,3,300)

mu=0
sigma=0.5

def G(x,mu,sigma):
    return (1/(np.sqrt(2*3.141592)*sigma))*np.exp(-(x-mu)**2/(2*sigma**2))
def LN(x,mu,sigma):
    return (1/(np.sqrt(2*3.141592)*sigma*x))*np.exp(-np.log(x-mu)**2/(2*sigma**2))
def relu(x):
    return np.maximum(0, x)


n_dots=30
dots=np.random.normal(mu,sigma,n_dots)
pals_verticals=[]
pals_horitzontals=[]

for i in range(n_dots):
    if dots[i]<np.log(3):
        pals_verticals.append([[dots[i],dots[i]],[0,np.exp(dots[i])]])
        pals_horitzontals.append([[dots[i],0],[np.exp(dots[i]),np.exp(dots[i])]])
    else:
        pals_verticals.append([[dots[i],dots[i]],[0,3]])
        pals_horitzontals.append([[dots[i],0],[3,3]])
    
exp_dots=np.exp(dots)
for i in range(n_dots):
    if exp_dots[i]<3:
        exp_dots[i]=exp_dots[i]
    else:
        exp_dots[i]=3
        
fig, axes=plt.subplots()

axes.plot([0,0],[0,3],color='black')

axes.plot([-3,3], [np.exp(0.5**2/2), np.exp(0.5**2/2)], ':', color='lightcoral')
for i in range(n_dots):
    plt.plot(pals_verticals[i][0],pals_verticals[i][1],color="#e6e6e6",linestyle='--')
    plt.plot(pals_horitzontals[i][0],pals_horitzontals[i][1],color="#e6e6e6",linestyle='--')

axes.plot(x_array,G(x_array,mu,sigma),label='normal distribution')
axes.plot(relu(LN(y_array,mu,sigma)[-291:]),y_array[-291:],label='lognormal distribution')
axes.plot(np.log(np.linspace(np.exp(-3),3,300)),np.linspace(np.exp(-3),3,300), color='gray',linestyle='--')

axes.scatter(dots,np.zeros(n_dots),c=dots,zorder=3)
axes.scatter(np.zeros(n_dots),exp_dots,c=dots,zorder=3)
axes.scatter([0],[np.exp(mu+sigma**2/2)],marker='*', color='red',label='lognormal mean',s=130,zorder=3)

axes.set_xlabel('normal values',fontsize=16)
axes.set_ylabel('lognormal values',fontsize=16)
axes.legend()
axes.set_title(f'$\mu$={mu},$\sigma$={sigma}')


plt.savefig(r'C:\Users\Usuario\Desktop\python\figures_amitges\mu0sigma5.png')

plt.show()







