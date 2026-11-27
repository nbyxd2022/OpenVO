import rosbag, cv2, numpy as np
from pathlib import Path
ts=[]
with rosbag.Bag(str(next(Path('.').glob('*.bag')))) as bag:
    for _,m,t in bag.read_messages(topics=['/camera/color/image_raw']):
        if not ts: print(m.encoding,m.width,m.height,m.step,m.header.frame_id,flush=True)
        assert m.encoding in ('rgb8','bgr8')
        a=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3)
        if m.encoding=='rgb8': a=cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
        assert cv2.imwrite('rgb/%06d.png'%len(ts),a)
        ts.append(m.header.stamp.to_nsec())
np.savetxt('image_ns.txt',ts,fmt='%d')
print(len(ts),np.percentile(np.diff(ts)*1e-9,[0,50,100]))
