from mediapipe.tasks.python import vision
import importlib
print('vision members:', [n for n in dir(vision) if not n.startswith('_')])
try:
    m = importlib.import_module('mediapipe.tasks.python.vision.face_landmarker')
    print('face_landmarker members:', [n for n in dir(m) if not n.startswith('_')][:400])
except Exception as e:
    print('import error:', e)
