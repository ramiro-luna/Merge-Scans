import cv2
import numpy as np
import sys
from PIL import Image

def detect_document(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            return approx

    return None

def crop_document(image):
    contour = detect_document(image)
    if contour is None:
        return image

    pts = contour.reshape(4, 2)
    rect = np.zeros((4,2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array([
        [0,0],
        [maxWidth-1,0],
        [maxWidth-1,maxHeight-1],
        [0,maxHeight-1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped

def enhance_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Noise reduction
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)

    # Sharpen
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharp = cv2.filter2D(denoised, -1, kernel)

    return sharp

def blend_images(img1, img2):
    # Convertir a escala de grises solo para la detección de puntos clave (SIFT)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Limitar nfeatures para evitar el error trainDescCollection[iIdx].rows < IMGIDX_ONE en imágenes muy grandes
    sift = cv2.SIFT_create(nfeatures=100000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # Buscar las mejores coincidencias
    good_matches = []
    if des1 is not None and des2 is not None and len(des1) >= 2 and len(des2) >= 2:
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)

        # Filtrar usando el ratio test de Lowe
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

    if len(good_matches) > 10:
        # Extraer coordenadas de las coincidencias
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Encontrar matriz de homografía para transformar img2 (mitad inferior) a las coordenadas de img1
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

        # Dimensiones de ambas imágenes originales en color
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Encontrar las esquinas de img2 después de ser proyectada
        corners_img2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners_img2, H)

        # Obtener los límites del lienzo necesario
        all_corners = np.concatenate((np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2), warped_corners), axis=0)
        
        [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

        # Matriz de traslación para no perder parte de la imagen si hay coordenadas negativas
        translation_dist = [-x_min, -y_min]
        H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]], dtype=np.float32)

        # Transformar img2 (color) hacia el lienzo combinado con la nueva traslación
        output_img = cv2.warpPerspective(img2, H_translation.dot(H), (x_max - x_min, y_max - y_min))

        img1_canvas = np.zeros_like(output_img)
        img1_canvas[translation_dist[1]:h1 + translation_dist[1], translation_dist[0]:w1 + translation_dist[0]] = img1
        
        mask1 = np.zeros((output_img.shape[0], output_img.shape[1]), dtype=np.uint8)
        mask1[translation_dist[1]:h1 + translation_dist[1], translation_dist[0]:w1 + translation_dist[0]] = 255
        
        img2_mask_orig = np.ones((h2, w2), dtype=np.uint8) * 255
        mask2 = cv2.warpPerspective(img2_mask_orig, H_translation.dot(H), (x_max - x_min, y_max - y_min))
        
        # Aplicamos compensación de color global a img2 para igualar el fondo de img1
        overlap = cv2.bitwise_and(mask1, mask2)
        if cv2.countNonZero(overlap) > 0:
            mean1 = cv2.mean(img1_canvas, mask=overlap)[:3]
            mean2 = cv2.mean(output_img, mask=overlap)[:3]
            diff = np.array(mean1) - np.array(mean2)
            
            output_img_float = output_img.astype(np.float32)
            for c in range(3):
                output_img_float[:,:,c] += diff[c]
            np.clip(output_img_float, 0, 255, out=output_img_float)
            output_img = output_img_float.astype(np.uint8)
            output_img = cv2.bitwise_and(output_img, output_img, mask=mask2)

        # Difuminado suave (feathering) en la unión
        dist1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)
        blend_width = 40.0
        alpha1 = np.clip(dist1 / blend_width, 0.0, 1.0)
        
        alpha1[mask2 == 0] = 1.0
        alpha2 = 1.0 - alpha1
        alpha1[mask1 == 0] = 0.0
        alpha2[mask1 == 0] = 1.0
        
        alpha1 = np.expand_dims(alpha1, axis=2)
        alpha2 = np.expand_dims(alpha2, axis=2)

        for c in range(3):
            output_img[:,:,c] = (img1_canvas[:,:,c] * alpha1[:,:,0] + output_img[:,:,c] * alpha2[:,:,0]).astype(np.uint8)

        return output_img
    else:
        print("No se encontraron suficientes puntos en común para unir. Uniendo de forma simple...")
        w = min(img1.shape[1], img2.shape[1])
        img1 = cv2.resize(img1, (w, int(img1.shape[0]*w/img1.shape[1])))
        img2 = cv2.resize(img2, (w, int(img2.shape[0]*w/img2.shape[1])))
        return np.vstack((img1, img2))

def main():
    import os
    paths = sys.argv[1:]
    if len(paths) < 2:
        print("Por favor provee 2 imágenes.")
        return

    # Verificar que los archivos realmente existan antes de cargarlos
    missing = []
    for p in paths:
        if not os.path.exists(p):
            missing.append(p)
            
    if missing:
        print(f"Error: No se lograron encontrar las siguientes imágenes en tu directorio actual ({os.getcwd()}):")
        for m in missing:
            print(f"  - {m}")
        print("Asegúrate de ejecutar el comando situado en la misma carpeta donde están guardadas o escribe la ruta completa a la imagen.")
        return

    print("Procesando y combinando imágenes (esto puede tomar unos segundos)...")
    print("Imágenes de origen que se están leyendo:")
    for p in paths:
        print(f"  -> {os.path.abspath(p)}")
        
    images = [cv2.imread(p) for p in paths]

    # No usamos crop_document ni enhance_image aquí
    # para no recortar la foto ignorando el texto manuscrito y no perder color.

    final = blend_images(images[0], images[1])

    # Armar ruta de output usando la ruta provista al comando original
    input_dir = os.path.dirname(paths[0])
    out_png = os.path.join(input_dir, "output.png") if input_dir else "output.png"
    out_pdf = os.path.join(input_dir, "output.pdf") if input_dir else "output.pdf"
    
    cv2.imwrite(out_png, final)
    
    # PDF save needs to convert from BGR to RGB
    final_rgb = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
    Image.fromarray(final_rgb).save(out_pdf)
    
    # Resolvemos a un string bonito usando la ruta directa donde lo corrió el usuario
    # para no confundir con resoluciones de links simbólicos o directorios físicos.
    user_friendly_path = os.getenv('PWD', os.getcwd())
    if input_dir:
        user_friendly_path = os.path.join(user_friendly_path, input_dir)
        
    print(f"¡Éxito! Las imágenes combinadas se han guardado en:")
    print(f"  - {os.path.join(user_friendly_path, 'output.png')}")
    print(f"  - {os.path.join(user_friendly_path, 'output.pdf')}")

if __name__ == "__main__":
    main()