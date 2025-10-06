import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

m_4=np.load(r"C:\Users\Usuario\Desktop\NN1\Python_Learning\m_I_4.npy")
m_3=np.load(r"C:\Users\Usuario\Desktop\NN1\Python_Learning\m_I_3.npy")
m_2=np.load(r"C:\Users\Usuario\Desktop\NN1\Python_Learning\m_I_2.npy")
m_1=np.load(r"C:\Users\Usuario\Desktop\NN1\Python_Learning\m_I_1.npy")
m_0=np.load(r"C:\Users\Usuario\Desktop\NN1\Python_Learning\m_I_1.npy")
m_neg1=np.load(r"C:\Users\Usuario\Desktop\NN1\Python_Learning\m_I_neg1.npy")

#sns.kdeplot(m_neg1,clip=(0,np.inf),'blue')
sns.kdeplot(m_0,clip=(0,np.inf),c='blue')
sns.kdeplot(m_1,clip=(0,np.inf),c='yellow')
sns.kdeplot(m_2,clip=(0,np.inf),c='orange')
sns.kdeplot(m_3,clip=(0,np.inf),c='red')
sns.kdeplot(m_4,clip=(0,np.inf),c='black')

plt.plot([np.mean(m_0),np.mean(m_0)+0.01],[0,0.28],c='blue')
plt.plot([np.mean(m_1),np.mean(m_1)+0.01],[0,0.28],c='yellow')
plt.plot([np.mean(m_2),np.mean(m_2)+0.01],[0,0.28],c='orange')
plt.plot([np.mean(m_3),np.mean(m_3)+0.01],[0,0.28],c='red')
plt.plot([np.mean(m_4),np.mean(m_4)+0.01],[0,0.28],c='black')
plt.xlim(0,20) 
plt.show()

plt.plot()

plt.scatter([0,1,2,3,4],[np.mean(m_0),np.mean(m_1),np.mean(m_2),np.mean(m_3),np.mean(m_4)])
plt.scatter([0,1,2,3,4],[np.std(m_0),np.std(m_1),np.std(m_2),np.std(m_3),np.std(m_4)])
plt.show()