import os
import numpy as np
from PIL import Image

output_dir = r"c:\Users\Lucca\OneDrive\Área de Trabalho\CP1 - GenAI & FrontEnd\CheckPoint_VAE_Pneumonia\test_images"
os.makedirs(output_dir, exist_ok=True)

# Gerar uma imagem base (simulando um fundo de raio-x genérico com ruído leve)
np.random.seed(42)
img_normal = np.random.randint(100, 150, size=(28, 28)).astype(np.uint8)
Image.fromarray(img_normal).save(os.path.join(output_dir, "teste_01_normal.png"))

# Gerar uma imagem com uma "anomalia" clara (um quadrado muito claro que o modelo não espera)
img_anomaly = img_normal.copy()
img_anomaly[8:20, 8:20] = 250
Image.fromarray(img_anomaly).save(os.path.join(output_dir, "teste_02_anomalia.png"))

print("Imagens criadas com sucesso na pasta test_images!")
