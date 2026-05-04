import cv2
import numpy as np
import glob
import os


pattern_size = (9, 9)
output_dir = "resultados"
os.makedirs(output_dir, exist_ok=True)

#pts 3D del tablero
objp = np.zeros((pattern_size[0]*pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)

objpoints = []
imgpointsL = []
imgpointsR = []

imgsL = sorted(glob.glob('C:/Users/monts/Downloads/practicaProyeccion3D/calib_izq/*.jpeg'))
imgsR = sorted(glob.glob('C:/Users/monts/Downloads/practicaProyeccion3D/calib_der/*.jpeg'))

print("Pares encontrados:", len(imgsL))

# deteccion de esquinas
for i, (imL, imR) in enumerate(zip(imgsL, imgsR)):

    imgL = cv2.imread(imL)
    imgR = cv2.imread(imR)

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    retL, cornersL = cv2.findChessboardCorners(grayL, pattern_size, flags)
    retR, cornersR = cv2.findChessboardCorners(grayR, pattern_size, flags)

    print(f"Par {i}: L={retL}, R={retR}")

    if retL and retR:

        cornersL = cv2.cornerSubPix(
            grayL, cornersL, (11,11), (-1,-1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        cornersR = cv2.cornerSubPix(
            grayR, cornersR, (11,11), (-1,-1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        objpoints.append(objp)
        imgpointsL.append(cornersL)
        imgpointsR.append(cornersR)

        cv2.drawChessboardCorners(imgL, pattern_size, cornersL, retL)
        cv2.drawChessboardCorners(imgR, pattern_size, cornersR, retR)

        cv2.imwrite(f"{output_dir}/corners_L_{i}.png", imgL)
        cv2.imwrite(f"{output_dir}/corners_R_{i}.png", imgR)

#validacion
if len(objpoints) < 3:
    print("ERROR: necesitas al menos 3 pares válidos")
    exit()

# calibracion indv
retL, mtxL, distL, _, _ = cv2.calibrateCamera(
    objpoints, imgpointsL, grayL.shape[::-1], None, None
)

retR, mtxR, distR, _, _ = cv2.calibrateCamera(
    objpoints, imgpointsR, grayR.shape[::-1], None, None
)

#calibracion este
retStereo, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints,
    imgpointsL,
    imgpointsR,
    mtxL, distL,
    mtxR, distR,
    grayL.shape[::-1],
    flags=cv2.CALIB_FIX_INTRINSIC
)

print("Matriz R:\n", R)
print("Vector T:\n", T)
print("Matriz E:\n", E)
print("Matriz F:\n", F)

# rectificacion
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtxL, distL,
    mtxR, distR,
    grayL.shape[::-1],
    R, T
)

mapLx, mapLy = cv2.initUndistortRectifyMap(
    mtxL, distL, R1, P1, grayL.shape[::-1], cv2.CV_32FC1
)

mapRx, mapRy = cv2.initUndistortRectifyMap(
    mtxR, distR, R2, P2, grayR.shape[::-1], cv2.CV_32FC1
)

#prueba de rec
imgL = cv2.imread(imgsL[0])
imgR = cv2.imread(imgsR[0])

rectL = cv2.remap(imgL, mapLx, mapLy, cv2.INTER_LINEAR)
rectR = cv2.remap(imgR, mapRx, mapRy, cv2.INTER_LINEAR)

cv2.imwrite(f"{output_dir}/rectificada_L.png", rectL)
cv2.imwrite(f"{output_dir}/rectificada_R.png", rectR)


check = rectL.copy()
for y in range(0, check.shape[0], 40):
    cv2.line(check, (0, y), (check.shape[1], y), (0,255,0), 1)

cv2.imwrite(f"{output_dir}/rect_check.png", check)

#disparidad
grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16*6,
    blockSize=5,
    P1=8*3*5**2,
    P2=32*3*5**2,
    uniquenessRatio=10,
    speckleWindowSize=50,
    speckleRange=32
)

disp = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

disp_norm = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX)
disp_norm = np.uint8(disp_norm)

cv2.imwrite(f"{output_dir}/disparidad.png", disp_norm)

# lineas epi
ptsL = np.squeeze(imgpointsL[0])[:20]
ptsR = np.squeeze(imgpointsR[0])[:20]

lines = cv2.computeCorrespondEpilines(ptsL.reshape(-1,1,2), 1, F)
lines = lines.reshape(-1,3)

imgL_epi = rectL.copy()
imgR_epi = rectR.copy()

for r_line, ptL, ptR in zip(lines, ptsL, ptsR):
    color = tuple(np.random.randint(0,255,3).tolist())

    x0, y0 = 0, int(-r_line[2]/r_line[1])
    x1, y1 = rectR.shape[1], int(-(r_line[2]+r_line[0]*rectR.shape[1])/r_line[1])

    cv2.line(imgR_epi, (x0,y0), (x1,y1), color, 1)
    cv2.circle(imgL_epi, tuple(ptL.astype(int)), 5, color, -1)

cv2.imwrite(f"{output_dir}/epilines_L.png", imgL_epi)
cv2.imwrite(f"{output_dir}/epilines_R.png", imgR_epi)

print(" Resultados guardados en carpeta 'resultados'")