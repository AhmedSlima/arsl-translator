import glob, cv2, numpy as np
P = "/tmp/photos/"
names = ["Right_Hand_Palm", "I_love_you_gesture", "Peace_Sign_jpg", "US_Navy_100504"]
W, H = 960, 720
out = cv2.VideoWriter("/tmp/demo_in.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
for n in names:
    img = cv2.imread(glob.glob(P + n + "*.jpg")[0]); img = cv2.flip(img, 1)  # live app flips again -> original orientation
    s = min(W / img.shape[1], (H - 120) / img.shape[0]); img = cv2.resize(img, None, fx=s, fy=s)
    c = np.full((H, W, 3), 40, np.uint8); y = (H - 120 - img.shape[0]) // 2; x = (W - img.shape[1]) // 2
    c[y:y + img.shape[0], x:x + img.shape[1]] = img
    for _ in range(30): out.write(c)
    for _ in range(10): out.write(np.full((H, W, 3), 40, np.uint8))
out.release()
