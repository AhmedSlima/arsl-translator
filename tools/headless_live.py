import sys, cv2
sys.path.insert(0, ".")
shots, n = [], [0]
def fake_imshow(name, frame):
    n[0] += 1; shots.append(frame.copy())
cv2.imshow = fake_imshow; cv2.destroyAllWindows = lambda: None
from arsl import live
live.run("/tmp/demo_in.mp4", "models/photo_demo.joblib", speak_each=False, mute=True, min_conf=0.6)
print("frames", len(shots))
# pick: frame 25 of each 40-frame block (after accept)
for i, f in enumerate([22, 62, 102, 142]):
    if f < len(shots): cv2.imwrite(f"/tmp/live_{i+1}.png", shots[f])
cv2.imwrite("/tmp/live_final.png", shots[-1])
