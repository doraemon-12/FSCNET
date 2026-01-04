import cv2
from basicsr import calculate_psnr
import numpy as np
from basicsr.utils.registry import METRIC_REGISTRY
# 读取原始图像和重建图像
img = cv2.imread('./basicsr/data/RockDataSet/DeepRockSR_test/carbonate2D/carbonate2D_test_HR/3654.png')
img2 = cv2.imread('./results/tabsuan2chidu/visualization/carbonate2D/3654_test_SISR_ClassicDIV2K_Large_90C6G4B_DLGSANet_SRx2_scratch_img_size_48_lr5e_4.png')  #'C://Users//leeseo//Desktop//MAN-main//test//Paied//SRRES//3694.png'   'C://Users//leeseo//Desktop//shiyan data////test//LDMN//3606.png'
#img2 = cv2.imread('C://Users//leeseo//Desktop//MAN-main//test//car_x4//3603.png')1srresnetsand_x2
PSNR = calculate_psnr(img, img2, crop_border=4)
# 计算原始图像和重建图像之间的 MSE 3612:28.3558 3654:28.7696
# 计算原始图像和重建图像之间的 MSE 3671:29.9608 3716:30.1103
print("PSNR",PSNR)