import json,pathlib,time
m=json.load(open('/home/apo/qwen4/deployment/arm64.manifest.json'));root=pathlib.Path('/var/lib/containerd/io.containerd.content.v1.content')
def sample():
 done=sum(l['size'] for l in m['layers'] if (root/'blobs/sha256'/l['digest'].split(':')[1]).exists())
 pending=sum(p.stat().st_size for p in (root/'ingest').glob('*/data'))
 return done+pending,done,pending
prev,t=sample(),time.monotonic()
for i in range(3):
 time.sleep(15);cur,now=sample(),time.monotonic()
 print(json.dumps({'time':time.strftime('%H:%M:%S'),'completed_GiB':round(cur[1]/2**30,3),'in_progress_GiB':round(cur[2]/2**30,3),'MB_per_s':round((cur[0]-prev[0])/1e6/(now-t),2)}),flush=True);prev,t=cur,now
