import numpy as np
import matplotlib.pyplot as plt

withoutarr=[5.806163071834518,8.71381828040163,5.774892069184252,6.511861236286287,6.533526883904332,4.480398160246379,7.299806919851199,6.089913674007913,6.2979107473026295,5.359016343850764]
witharr=[3.6992198610552793,3.8057279189233713,3.208759947459467,3.4628071782271475,3.3569561254879776,4.568340996149325,3.4349086958957367,4.09329549902,3.7288305938289055,4.5391368916957635]

plt.scatter([0],[6],c='white')
plt.scatter(np.ones(len(withoutarr)),withoutarr,c='blue')
plt.scatter(2*np.ones(len(witharr)),witharr,c='blue')
plt.scatter([3],[6],c='white')
plt.errorbar(1,np.mean(withoutarr),np.std(withoutarr),c='black')
plt.errorbar(2,np.mean(witharr),np.std(witharr),c='black')
plt.show()
print(len(witharr))