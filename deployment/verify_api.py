"""Check health and real non-thinking text generation via the public API."""
import json,time,urllib.request,pathlib
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
base='http://127.0.0.1:8000';start=time.monotonic()
for attempt in range(180):
 try:
  with urllib.request.urlopen(base+'/health',timeout=3) as r:
   if r.status==200:break
 except Exception:
  if attempt%6==0:print(f'waiting for API: {int(time.monotonic()-start)}s',flush=True)
  time.sleep(5)
else:raise SystemExit('API did not become healthy')
with urllib.request.urlopen(base+'/v1/models',timeout=10) as r:models=json.load(r)
payload={'model':'Qwen4-35B-A3B-Uncensored','messages':[{'role':'user','content':'请用中文一句话说明什么是张量并行。'}],'max_tokens':128,'temperature':0,'chat_template_kwargs':{'reasoning_effort':'off'}}
request=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
t=time.monotonic()
with urllib.request.urlopen(request,timeout=300) as r:answer=json.load(r)
content=answer['choices'][0]['message'].get('content')
assert content and content.strip(),answer
result={'models':models,'request':payload,'response':answer,'request_seconds':round(time.monotonic()-t,3)}
pathlib.Path('/home/apo/qwen4/deployment/api-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
