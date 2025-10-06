import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Load images
fig_1 = mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\mu0sigma5.png')
fig_2 = mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\mu0sigma10.png')
fig_3 = mpimg.imread(r'C:\Users\Usuario\Desktop\python\figures_amitges\muarranjatigma10.png')

# Create subplots with very small horizontal spacing
fig, axes = plt.subplots(1, 3, figsize=(28, 28), gridspec_kw={'wspace': 0.01})

axes[0].imshow(fig_1)
axes[0].axis('off')
axes[1].imshow(fig_2)
axes[1].axis('off')
axes[2].imshow(fig_3)
axes[2].axis('off')

# Optional: reduce margins around the figure
plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

plt.show()




