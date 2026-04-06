import numpy as np
from PIL import Image

image_path = 'MTCDN/dataset/Gloucester/test/label/GL4.png'
image = Image.open(image_path)
label1 = np.array(image)

label2 = label1[:, :, 0]
label3 = np.where(label2 > 0, 1, label2)

print(label1.shape)
print(label1)
print(label2.shape)
print(label2)
print(label3.shape)
print(label3)