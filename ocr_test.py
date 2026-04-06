from PIL import Image
import pytesseract
import cv2
import numpy as np
import re

from main import ReceiptRequest, parse_receipt

DEBUG_CROP = False

def _order_points(pts: np.ndarray) -> np.ndarray:
	# pts: (4,2)
	rect = np.zeros((4, 2), dtype="float32")
	s = pts.sum(axis=1)
	rect[0] = pts[np.argmin(s)]  # top-left
	rect[2] = pts[np.argmax(s)]  # bottom-right
	diff = np.diff(pts, axis=1)
	rect[1] = pts[np.argmin(diff)]  # top-right
	rect[3] = pts[np.argmax(diff)]  # bottom-left
	return rect


def trim_receipt_borders(img_bgr: np.ndarray, pad: int = 12) -> np.ndarray:
	"""
	Tight-crop a (mostly) receipt image by segmenting the bright, low-saturation paper area.
	Keeps a small padding so we don't cut off text near edges.
	"""
	if img_bgr is None or img_bgr.size == 0:
		return img_bgr

	h, w = img_bgr.shape[:2]
	hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
	_, s, v = cv2.split(hsv)

	# On already-warped receipts, paper tends to be bright with low saturation.
	v_thr = int(np.percentile(v, 55))
	s_thr = int(np.percentile(s, 60))
	mask = cv2.inRange(hsv, (0, 0, v_thr), (180, s_thr, 255))
	mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
	mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
	if DEBUG_CROP:
		cv2.imwrite("trim_mask_hsv.png", mask)

	contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not contours:
		contours = []

	def _crop_from_contour(c: np.ndarray) -> np.ndarray:
		x, y, ww, hh = cv2.boundingRect(c)
		x0 = max(0, x - pad)
		y0 = max(0, y - pad)
		x1 = min(w, x + ww + pad)
		y1 = min(h, y + hh + pad)
		out = img_bgr[y0:y1, x0:x1]
		return out if out.size else img_bgr

	if contours:
		c = max(contours, key=cv2.contourArea)
		if cv2.contourArea(c) >= 0.25 * (h * w):
			return _crop_from_contour(c)

	# Fallback: edge-based trim. Metallic backgrounds can also be bright/low-sat,
	# but the receipt paper boundary usually forms a strong contour.
	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	gray = cv2.GaussianBlur(gray, (5, 5), 0)
	edges = cv2.Canny(gray, 40, 140)
	edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
	edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=1)
	if DEBUG_CROP:
		cv2.imwrite("trim_edges.png", edges)

	contours2, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not contours2:
		return img_bgr

	# Pick the best tall-ish contour by score.
	best = None
	best_score = -1e18
	for c2 in contours2:
		area = float(cv2.contourArea(c2))
		if area < 0.08 * (h * w):
			continue
		rect_rot = cv2.minAreaRect(c2)
		(_, _), (rw, rh), _ = rect_rot
		rw = float(rw)
		rh = float(rh)
		if rw < 1 or rh < 1:
			continue
		aspect = max(rw, rh) / max(1.0, min(rw, rh))
		if aspect < 1.6:
			continue
		score = (area ** 0.5) * min(4.0, aspect)
		if score > best_score:
			best_score = score
			best = c2

	if best is None:
		best = max(contours2, key=cv2.contourArea)

	return _crop_from_contour(best)


def auto_crop_receipt(img_bgr: np.ndarray) -> np.ndarray:
	"""
	Attempt to find the receipt in the photo and warp-crop it (document scanner style).
	If detection fails, return the original image.
	"""
	if img_bgr is None or img_bgr.size == 0:
		return img_bgr

	h0, w0 = img_bgr.shape[:2]
	scale = 900.0 / max(h0, w0)
	if scale < 1.0:
		small = cv2.resize(img_bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
	else:
		small = img_bgr.copy()

	def _crop_bbox_from_contour(c: np.ndarray, pad_frac: float = 0.03) -> np.ndarray | None:
		# Crop a padded bounding box (fast + stable).
		x, y, ww, hh = cv2.boundingRect(c)
		h, w = small.shape[:2]
		pad_x = max(10, int(pad_frac * w))
		pad_y = max(10, int(pad_frac * h))
		x0 = max(0, x - pad_x)
		y0 = max(0, y - pad_y)
		x1 = min(w, x + ww + pad_x)
		y1 = min(h, y + hh + pad_y)
		if (x1 - x0) < 80 or (y1 - y0) < 80:
			return None

		if scale < 1.0:
			# Map bbox to original image coordinates.
			X0 = int(x0 / scale)
			Y0 = int(y0 / scale)
			X1 = int(x1 / scale)
			Y1 = int(y1 / scale)
			H, W = img_bgr.shape[:2]
			X0 = max(0, min(W - 1, X0))
			Y0 = max(0, min(H - 1, Y0))
			X1 = max(1, min(W, X1))
			Y1 = max(1, min(H, Y1))
			out = img_bgr[Y0:Y1, X0:X1]
			return out if out.size else None

		out = small[y0:y1, x0:x1]
		return out if out.size else None

	def _warp_from_quad(rect: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
		dst = np.array(
			[
				[0, 0],
				[max_w - 1, 0],
				[max_w - 1, max_h - 1],
				[0, max_h - 1],
			],
			dtype="float32",
		)
		M = cv2.getPerspectiveTransform(rect, dst)
		warped_small = cv2.warpPerspective(small, M, (max_w, max_h))

		# Map the warp back to full-resolution by re-doing transform on original image.
		if scale < 1.0:
			rect_full = rect / scale
			max_w_full = int(max_w / scale)
			max_h_full = int(max_h / scale)
			dst_full = np.array(
				[
					[0, 0],
					[max_w_full - 1, 0],
					[max_w_full - 1, max_h_full - 1],
					[0, max_h_full - 1],
				],
				dtype="float32",
			)
			M_full = cv2.getPerspectiveTransform(rect_full.astype("float32"), dst_full)
			return cv2.warpPerspective(img_bgr, M_full, (max_w_full, max_h_full))

		return warped_small

	def _score_contour(c: np.ndarray) -> float:
		# Prefer tall-ish rectangles near the center with good fill.
		area = float(cv2.contourArea(c))
		if area <= 1.0:
			return -1e9
		rect_rot = cv2.minAreaRect(c)
		(cx, cy), (rw, rh), _ = rect_rot
		rw = float(rw)
		rh = float(rh)
		if rw < 1 or rh < 1:
			return -1e9
		aspect = max(rw, rh) / max(1.0, min(rw, rh))
		# Receipts are typically tall (aspect > ~2). Penalize otherwise.
		if aspect < 1.6:
			return -1e6
		box = cv2.boxPoints(rect_rot)
		box_area = float(cv2.contourArea(box))
		extent = area / max(1.0, box_area)  # how well it fills the rotated box

		h, w = small.shape[:2]
		center_dist = np.hypot((cx - w / 2.0) / w, (cy - h / 2.0) / h)
		center_score = 1.0 - min(1.0, center_dist)  # 1 at center, 0 far away

		# Weighted score: area matters, but avoid huge background blobs via extent + center.
		return (area ** 0.5) * (0.7 + 0.6 * extent) * (0.6 + 0.6 * center_score) * (0.8 + 0.2 * min(6.0, aspect) / 6.0)

	def _best_contour(contours: list[np.ndarray]) -> np.ndarray | None:
		if not contours:
			return None
		best = None
		best_score = -1e18
		for c in contours:
			s = _score_contour(c)
			if s > best_score:
				best_score = s
				best = c
		return best

	def _warp_from_contour(c: np.ndarray) -> np.ndarray | None:
		area = float(cv2.contourArea(c))
		if area < 0.02 * (small.shape[0] * small.shape[1]):
			return None
		rect_rot = cv2.minAreaRect(c)
		box = cv2.boxPoints(rect_rot)
		box = np.array(box, dtype="float32")
		rect = _order_points(box)
		(tl, tr, br, bl) = rect
		widthA = np.linalg.norm(br - bl)
		widthB = np.linalg.norm(tr - tl)
		maxWidth = int(max(widthA, widthB))
		heightA = np.linalg.norm(tr - br)
		heightB = np.linalg.norm(tl - bl)
		maxHeight = int(max(heightA, heightB))
		if maxWidth < 140 or maxHeight < 140:
			return None
		return trim_receipt_borders(_warp_from_quad(rect, maxWidth, maxHeight))

	# Strategy 1: edge-based contour quad (works well when the receipt border is visible).
	gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
	gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
	edges = cv2.Canny(gray_blur, 50, 160)
	edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
	if DEBUG_CROP:
		cv2.imwrite("crop_edges.png", edges)

	contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	best_quad: np.ndarray | None = None
	best_area = 0.0
	if contours:
		for c in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
			peri = cv2.arcLength(c, True)
			approx = cv2.approxPolyDP(c, 0.02 * peri, True)
			if len(approx) != 4:
				continue
			area = cv2.contourArea(approx)
			if area > best_area:
				best_area = area
				best_quad = approx.reshape(4, 2)

	if best_quad is not None:
		min_area = 0.10 * (small.shape[0] * small.shape[1])
		if best_area >= min_area:
			rect = _order_points(best_quad.astype("float32"))
			(tl, tr, br, bl) = rect
			widthA = np.linalg.norm(br - bl)
			widthB = np.linalg.norm(tr - tl)
			maxWidth = int(max(widthA, widthB))
			heightA = np.linalg.norm(tr - br)
			heightB = np.linalg.norm(tl - bl)
			maxHeight = int(max(heightA, heightB))
			if maxWidth >= 120 and maxHeight >= 120:
				return _warp_from_quad(rect, maxWidth, maxHeight)

	# If edges don't give a clean quad, still try a rotated-rect warp from the best edge contour.
	if contours:
		best_edge = _best_contour(sorted(contours, key=cv2.contourArea, reverse=True)[:20])
		if best_edge is not None:
			# Prefer a fast bbox crop first (more stable than warping on noisy edges).
			cropped = _crop_bbox_from_contour(best_edge, pad_frac=0.035)
			if cropped is not None:
				return cropped
			warped = _warp_from_contour(best_edge)
			if warped is not None:
				return warped

	# Strategy 2: brightness segmentation (better for textured backgrounds / weak edges).
	# Receipts are usually the brightest large region in the image.
	# Use Otsu to split bright receipt vs darker background, then fit a rotated rectangle.
	_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
	mask = cv2.medianBlur(mask, 5)
	mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
	mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
	if DEBUG_CROP:
		cv2.imwrite("crop_mask_otsu.png", mask)

	contours2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	def _warp_from_mask_contours(contours: list[np.ndarray]) -> np.ndarray | None:
		c = _best_contour(contours)
		if c is None:
			return None
		return _warp_from_contour(c)

	warped = _warp_from_mask_contours(contours2)
	if warped is not None:
		return trim_receipt_borders(warped)

	# Strategy 3: HSV segmentation (receipt tends to be bright with low saturation).
	hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
	h, s, v = cv2.split(hsv)
	# Dynamic thresholds based on image distribution.
	v_thr = int(np.percentile(v, 70))
	s_thr = int(np.percentile(s, 45))
	mask_hsv = cv2.inRange(hsv, (0, 0, v_thr), (180, s_thr, 255))
	mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
	mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
	if DEBUG_CROP:
		cv2.imwrite("crop_mask_hsv.png", mask_hsv)

	contours3, _ = cv2.findContours(mask_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	warped = _warp_from_mask_contours(contours3)
	if warped is not None:
		return trim_receipt_borders(warped)

	return img_bgr


def deskew(gray: np.ndarray) -> np.ndarray:
	coords = np.column_stack(np.where(gray < 200))
	if coords.size == 0:
		return gray

	angle = cv2.minAreaRect(coords)[-1]
	if angle < -45:
		angle = -(90 + angle)
	else:
		angle = -angle

	# Ignore tiny estimated rotations from OCR noise.
	if abs(angle) < 0.3:
		return gray

	(h, w) = gray.shape[:2]
	center = (w // 2, h // 2)
	M = cv2.getRotationMatrix2D(center, angle, 1.0)
	return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_receipt(path: str) -> tuple[Image.Image, Image.Image]:
	img = cv2.imread(path)
	img = auto_crop_receipt(img)
	img = trim_receipt_borders(img)
	# Debug: save the cropped/warped receipt so you can inspect it.
	cv2.imwrite("cropped_receipt.png", img)
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

	# Boost local contrast for thermal paper gradients.
	clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
	gray = clahe.apply(gray)

	# Upscale before binarization to preserve thin characters.
	gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
	gray = deskew(gray)

	# Denoise while preserving edges.
	gray = cv2.bilateralFilter(gray, d=7, sigmaColor=45, sigmaSpace=45)

	# Generate two variants; some receipts work better with one or the other.
	_, bw_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
	bw_adaptive = cv2.adaptiveThreshold(
		gray,
		255,
		cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
		cv2.THRESH_BINARY,
		31,
		9,
	)

	return Image.fromarray(np.uint8(bw_otsu)), Image.fromarray(np.uint8(bw_adaptive))


def score_ocr_text(text: str) -> int:
	# Prioritize text that looks like a receipt body with item prices.
	money_hits = len(re.findall(r"\d+[\.,]\d{2}", text))
	alpha_hits = len(re.findall(r"[A-Za-z]{3,}", text))
	item_like_hits = len(re.findall(r"[A-Za-z].*\d+[\.,]\d{2}", text))
	return money_hits * 6 + alpha_hits + item_like_hits * 8


def extract_text_best_effort(images: tuple[Image.Image, Image.Image]) -> str:
	candidates: list[str] = []
	configs = (
		"--oem 3 --psm 4",
		"--oem 3 --psm 6",
	)

	for image in images:
		for config in configs:
			text = pytesseract.image_to_string(image, config=config)
			candidates.append(text)

	return max(candidates, key=score_ocr_text)


# images = preprocess_receipt("full-image.jpeg")
images = preprocess_receipt("full-image.jpeg")
text = extract_text_best_effort(images)
data = ReceiptRequest(text=text)
result = parse_receipt(data)
print(result)
calculated = sum(item['price'] * item['quantity'] for item in result['items'])
extracted = result['extractedTotal']
if abs(calculated - extracted) > 0.10:
    print(f"Warning: total mismatch. Calculated {calculated}, got {extracted}")
else:
    print(f"Total matches: {calculated}")
