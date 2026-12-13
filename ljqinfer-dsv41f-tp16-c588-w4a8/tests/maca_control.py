"""Standard ASGI control plane on the bare SDK host (no mock generation)."""
import asyncio
import json
from server import engine_server, server

async def request(app, method, path, body=None):
    raw=json.dumps(body or {}).encode(); sent=[]
    async def receive():
        return {'type':'http.request','body':raw,'more_body':False}
    async def send(message):
        sent.append(message)
    await app({'type':'http','asgi':{'version':'3.0'},'http_version':'1.1',
               'method':method,'scheme':'http','path':path,'raw_path':path.encode(),
               'query_string':b'','headers':[(b'content-type',b'application/json'),(b'x-api-key',b'control-test')],
               'server':('localhost',80),'client':('localhost',0)},receive,send)
    return sent[0]['status'],json.loads(b''.join(x.get('body',b'') for x in sent[1:]))

async def main():
    server.API_KEY = "control-test"  # isolated in-process ASGI test
    async with server.lifespan(server.app),engine_server.lifespan(engine_server.app):
        code,body=await request(server.app,'GET','/v1/models');assert code==200 and body['data'],(code,body)
        body={'model':body['data'][0]['id'],'messages':[{'role':'user','content':'你好，C588。'}], 'max_tokens':1}
        code,count=await request(server.app,'POST','/v1/messages/count_tokens',body);assert code==200 and count['input_tokens']>0,(code,count)
        print(count)
        for method,path in [('GET','/health'),('POST','/generate')]:
            code,result=await request(engine_server.app,method,path,{});assert code==503,(code,result)

if __name__=='__main__': asyncio.run(main())
