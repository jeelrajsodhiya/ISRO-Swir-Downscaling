import shutil, sys
shutil.copy("configs/config.yaml", "configs/config_unet.yaml")
txt = open("configs/config_unet.yaml", encoding="utf-8").read()
txt = txt.replace('name: "srcnn"', 'name: "unet"')
open("configs/config_unet.yaml", "w", encoding="utf-8").write(txt)
print("config_unet.yaml ready — model.name = unet")
