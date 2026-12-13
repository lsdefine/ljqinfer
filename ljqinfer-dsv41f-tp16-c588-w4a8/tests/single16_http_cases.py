import json,time,requests

def exercise(front):
    cases=[('code','What does Python sum(x*x for x in range(4)) return? Answer with only the integer.',24),('zh','写一篇至少三百字的短文，描述雨后清晨沿着河岸散步时所见的景色。不要列提纲，直接写正文。',128),('en','Write at least three hundred words about why a city gardener keeps a notebook. Give concrete details in continuous English prose.',128)]
    for path in ('chat/completions','messages'):
        chat=path.startswith('chat');url='http://127.0.0.1:18293/v1/'+path
        for name,text,limit in cases:
            stream=name!='code';body=dict(model=front.MODEL_NAME,messages=[dict(role='user',content=text)],max_tokens=limit,temperature=0,stream=stream);body.update(dict(reasoning_effort='none') if chat else dict(thinking=dict(type='disabled')));t=time.monotonic();resp=requests.post(url,json=body,headers={'x-api-key':front.API_KEY},stream=stream,timeout=160);resp.raise_for_status();result='';done=False
            if stream:
                for line in resp.iter_lines():
                    if not line.startswith(b'data:'):continue
                    raw=line[5:].strip()
                    if raw==b'[DONE]':done=True;break
                    x=json.loads(raw)
                    if chat:
                        for c in x.get('choices',[]):result+=c.get('delta',{}).get('content') or ''
                    else:
                        if x.get('type')=='message_stop':done=True
                        result+=x.get('delta',{}).get('text','')
            else:
                x=resp.json();result=x['choices'][0]['message']['content'] if chat else x['content'][0]['text'];done=True
            wall=time.monotonic()-t;print('HTTP_CASE',json.dumps(dict(path=path,case=name,status=resp.status_code,done=done,wall_s=wall,text=result),ensure_ascii=False),flush=True);assert done and result and '\ufffd' not in result
            if not stream:assert result.strip()=='14',result
