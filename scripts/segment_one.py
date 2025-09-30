from fashion_trend_intel.preprocess import segment_one_image
from fashion_trend_intel.postprocess import display_with_overlay_and_legend
from fashion_trend_intel.config import cfg

from random import randint


img_number = randint(0,49)

# enlever le commentaire et choisir un chiffre pour afficher un overlay en particulier 
# img_number = 49

# si .jpeg/jpg modifier le format dans img_path
img_path = cfg.DATA_RAW_IMGS / f"image_{img_number}.png"
mask_gt = cfg.DATA_RAW_MASKS / f"mask_{img_number}.png"

print("Envoi de l'image au serveur")
mask_pred = segment_one_image(img_path)
print("Masque crée, création de l'affichage")
display_with_overlay_and_legend(img_number,img_path,mask_gt, mask_pred, show=True)
