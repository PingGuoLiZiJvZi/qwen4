"""Loopback-only relay for this public registry; bypass host Docker proxy."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import requests, ssl
class Relay(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def do_HEAD(self): self.relay(True)
 def do_GET(self): self.relay(False)
 def relay(self,head):
  if not (self.path=='/v2/' or self.path.startswith('/v2/ascend/vllm-ascend/')):
   self.send_error(404);return
  session=requests.Session();session.trust_env=False
  headers={k:v for k,v in self.headers.items() if k.lower() in ('accept','range','user-agent')}
  try:
   with session.request('HEAD' if head else 'GET','https://quay.nju.edu.cn'+self.path,headers=headers,stream=True,timeout=(20,90)) as r:
    self.send_response(r.status_code)
    for k,v in r.headers.items():
     if k.lower() in ('content-type','content-length','docker-content-digest','docker-distribution-api-version','content-range','accept-ranges'):self.send_header(k,v)
    self.send_header('Connection','close');self.end_headers()
    if not head:
     for chunk in r.iter_content(1024*1024):self.wfile.write(chunk)
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception as e:
   print(type(e).__name__,str(e),flush=True)
   self.close_connection=True
server=ThreadingHTTPServer(('127.0.0.1',18555),Relay)
ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain('/home/apo/qwen4/deployment/registry-local.crt','/home/apo/qwen4/deployment/registry-local.key')
server.socket=ctx.wrap_socket(server.socket,server_side=True)
server.serve_forever()
