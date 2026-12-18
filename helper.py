import cv2
from datetime import datetime
import threading

def warn(msg):
    print("Warning: " + msg)

class fastCam(object):
    '''Low latency cam caputre. From one thread, keep emptying the hw pipelines in cases where the processing fps
       is low, by read and discard. Return the latest read image to main thread when read() method called'''
    def readFromCam(self):
        while self.run:
            status, img = self.cam.read()
            self.sem.acquire()
            self.img = img
            self.status = status
            self.sem.release()
    def __init__(self, cam = 0):
        self.cam = cv2.VideoCapture(cam)
        if self.cam is None:
            warn("Unable to open Camera")
        else:
            self.sem = threading.Semaphore(1)
            self.thread = threading.Thread(target=self.readFromCam)
        self.status, self.img = self.cam.read()
        self.outImg = None
        self.run = 1
        self.thread.start()
    def stop(self):
        self.run = None
        self.thread.join()
    def read(self):
        self.sem.acquire()
        #self.outImg = self.img.copy()
        self.outImg = self.img
        self.sem.release()
        return self.status, self.outImg
    def get(self,x):
        return self.cam.get(x)
    def isOpened(self):
        return self.cam.isOpened()
    def release(self):
        self.run = None
        self.thread.join()
        self.cam.release()

    
class fpsOverlay(object):
    '''Creates a cv window with the name provided during class instance creation. And then keeps on displaying
       the image every time .imshow() is called, along with FPS overlay'''
    def __init__(self, windowName):
        self.windowName = windowName
        self.lastTimeStamp = datetime.now()
        self.avgFPS = 0
    def imshow(self, img):
        now = datetime.now()
        delta = (now - self.lastTimeStamp);
        delta = delta.seconds * 1000 + delta.microseconds/1000
        self.lastTimeStamp = now;
        instFPS = (1e3/delta) if (delta>0) else (1e3/(1e3 + delta));
        self.avgFPS = self.avgFPS * 0.7 + instFPS *0.3;
        cv2.putText(img, 'FPS=' + str(self.avgFPS), (10,10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0))
        cv2.imshow(self.windowName, img)
