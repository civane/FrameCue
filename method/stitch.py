import numpy as np

from PIL import Image

import subprocess, json

Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

def read(file,n):
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(file),'-frames:v',str(n),'-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    return np.frombuffer(data,np.uint8).reshape(n,720,1280,3)

def encode(file,frames,count):
    frames=iter(frames)
    frame=next(frames)
    h,w=frame.shape[:2]
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','16','-i','pipe:0','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-crf','15','-color_range','tv','-color_primaries','bt709','-colorspace','bt709','-color_trc','iec61966-2-1','-movflags','+faststart',str(file)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        proc.stdin.write(frame.tobytes())
        for frame in frames: proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError(str(file))
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,avg_frame_rate','-of','json',str(file)]))['streams'][0]
    assert (info['width'],info['height'],int(info['nb_read_frames']),info['avg_frame_rate'])==(w,h,count,'16/1')

def join(prev, nxt):
    delta=(prev[-1].astype('float32')-nxt[0].astype('float32'))@Y
    small=np.asarray(Image.fromarray(delta).resize((832,480),Image.Resampling.BOX))
    blocks=small.reshape(10,48,13,64).transpose(0,2,1,3).reshape(10,13,-1)
    lo,hi=np.quantile(blocks,[.1,.9],axis=2,keepdims=True)
    means=np.clip(blocks,lo,hi).mean(2).astype('float32')
    offset=np.asarray(Image.fromarray(means).resize((1280,720),Image.Resampling.BILINEAR))
    tail=nxt[1:].copy()
    for j in range(min(8,len(tail))):
        tail[j]=np.rint(np.clip(tail[j].astype('float32')+offset[:,:,None]*((8-j)/9),0,255))
    return np.concatenate([prev,tail])
