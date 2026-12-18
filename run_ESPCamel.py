#!/usr/bin/env python3
import argparse
import cv2
import matplotlib
import numpy as np
import os
import torch
import matplotlib.pyplot as plt
from helper import fastCam, fpsOverlay

from depth_anything_v2.dpt import DepthAnythingV2


import json
from websocket import create_connection
import time
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0"
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")  # suppress AV_LOG_ERROR (16) such as mjpeg overread 8

#RTSP port on remote device
port = "8554"

class steering(object):
    def __init__(self, uri):
        self.ws = create_connection(uri)
        self.cmd = "stop"
    def send_cmd(self, command="forward"):
        speed = 90
        time = 200
        if command == "cont":
            command = self.cmd
        else:
            self.cmd = command
        match(command):
            case "forward": msg =  {"cmd": "forward", "value": 0, "speed": speed, "time_ms": time}
            case "left": msg =  {"cmd": "forward", "value": -30, "speed": speed, "time_ms": time}
            case "right": msg =  {"cmd": "forward", "value": 30, "speed": speed, "time_ms": time}
            case "backward": msg = {"cmd": "backward", "value": 0, "speed": speed, "time_ms": time}
            case _: msg = {"cmd": "stop"}
        payload = json.dumps(msg)
        #print("->", payload)
        self.ws.send(payload)
        try:
            resp = self.ws.recv()
            #print("<-", resp)
        except Exception as e:
            print("No response or recv error:", e)
    def __close__(self):
        self.ws.close()

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Depth Anything V2')
    
    parser.add_argument('--input-size', type=int, default=518)
    
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    
    parser.add_argument('--pred-only', dest='pred_only', action='store_true', help='only display the prediction')
    parser.add_argument('--grayscale', dest='grayscale', action='store_true', help='do not apply colorful palette')
    parser.add_argument('host', help='IP adress of rover')
    
    args = parser.parse_args()
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    depth_anything = DepthAnythingV2(**model_configs[args.encoder])
    depth_anything.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{args.encoder}.pth', map_location='cpu', weights_only=True))
    depth_anything = depth_anything.to(DEVICE).eval()
    
    margin_width = 50
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')
    
    #raw_video = cv2.VideoCapture(0)
    uri = f"rtsp://{args.host}:{port}/mjpeg/1"
    print("Connecting to", uri)
    
    raw_video = fastCam(uri)

    frame_width, frame_height = int(raw_video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(raw_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate = int(raw_video.get(cv2.CAP_PROP_FPS))
        
    if args.pred_only: 
        output_width = frame_width
    else: 
        output_width = frame_width * 2 + margin_width
    aspect = 3.33
    crop_centre = frame_height*1/4
    crop_begin = int(crop_centre - frame_width/aspect/2)
    crop_end =   int(crop_centre + frame_width/aspect/2)
    out_height = crop_end - crop_begin
    plt.ion()
    st = steering(f'ws://{args.host}:9000/motion')
    thresh = 4
    window = fpsOverlay("Output")
    try:        
        while raw_video.isOpened():
            time.sleep(0.1) #To avoid motion blurred captures
            ret, raw_frame = raw_video.read()
            if not ret:
                break
        
            raw_frame = raw_frame[crop_begin:crop_end,:]  #Crop the image to same aspect ratio as training image
            depth = depth_anything.infer_image(raw_frame, args.input_size)
            print(np.min(depth), np.max(depth))
            

            ldepth = np.max(depth, axis=0)
            plt.clf()
            plt.plot(ldepth)
            plt.draw()
            #plt.pause()
            #plt.show()

            l_edge = int(len(ldepth)/4)
            r_edge = int(len(ldepth)*3/4)

            if max(ldepth[l_edge:r_edge]) < thresh:
                #Steer Forward
                command = "forward"
            elif max(ldepth[:l_edge]) < thresh:
                #Steer left
                command = "left"
            elif max(ldepth[r_edge:]) < thresh:
                #Steer right
                command = "right"
            else:
                command = "backward"
            
            depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
            depth = depth.astype(np.uint8)
            
            if args.grayscale:
                depth = np.repeat(depth[..., np.newaxis], 3, axis=-1)
            else:
                depth = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
            
            if args.pred_only:
                window.imshow(depth)
            else:
                split_region = np.ones((out_height, margin_width, 3), dtype=np.uint8) * 255
                combined_frame = cv2.hconcat([raw_frame, split_region, depth])
                
                window.imshow(combined_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            print(command)
            st.send_cmd(command)
    finally: 
        st.send_cmd("stop")
        raw_video.release()
